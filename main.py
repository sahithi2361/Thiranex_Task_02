"""
SegmentIQ — FastAPI Backend
Run with:  uvicorn main:app --reload --port 8000
Docs at:   http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import numpy as np
import pandas as pd
import joblib
import json
import os
import io
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ──────────────────────────────────────────────
#  App setup
# ──────────────────────────────────────────────

app = FastAPI(
    title="SegmentIQ API",
    description="Customer segmentation ML backend",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
#  Global state
# ──────────────────────────────────────────────
FEATURES = ["age", "annual_income", "spending_score", "total_purchases"]
SEGMENT_NAMES = {
    0: "Premium Loyalists",
    1: "At-Risk Churners",
    2: "New Potentials",
    3: "Bargain Hunters",
}
SEGMENT_DESCRIPTIONS = {
    0: "High value, frequent buyer. Prioritize retention rewards.",
    1: "Declining engagement. Trigger win-back campaign.",
    2: "Recent acquisition. Nurture with onboarding content.",
    3: "Price-sensitive. Target with discount promotions.",
}

MODEL_PATH  = "model.pkl"
SCALER_PATH = "scaler.pkl"
META_PATH   = "model_meta.json"
DATA_PATH   = "customers_segmented.csv"

model:  Optional[KMeans] = None
scaler: Optional[StandardScaler] = None
meta:   Dict[str, Any] = {}
df_customers: Optional[pd.DataFrame] = None


def load_artifacts() -> bool:
    """Load model + scaler from disk on startup (or after training)."""
    global model, scaler, meta, df_customers
    loaded = False

    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model  = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        loaded = True
        print("✅ Model & scaler loaded from disk")

    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            meta = json.load(f)

    if os.path.exists(DATA_PATH):
        df_customers = pd.read_csv(DATA_PATH)

    return loaded


# Load on startup
load_artifacts()


# ──────────────────────────────────────────────
#  Pydantic schemas
# ──────────────────────────────────────────────
class TrainRequest(BaseModel):
    n_clusters:   int = Field(4,       ge=2, le=10,  description="Number of clusters")
    algorithm:    str = Field("kmeans",              description="kmeans | dbscan | hierarchical")
    random_state: int = Field(42,                    description="Random seed")
    eps:          float = Field(0.5,   gt=0,         description="DBSCAN eps")
    min_samples:  int = Field(10,      ge=1,         description="DBSCAN min_samples")


class PredictRequest(BaseModel):
    age:              float = Field(..., ge=0,   le=120)
    annual_income:    float = Field(..., ge=0,   le=500, description="Annual income in k$")
    spending_score:   float = Field(..., ge=1,   le=100)
    total_purchases:  float = Field(..., ge=0)


class PredictResponse(BaseModel):
    segment:      int
    segment_name: str
    description:  str
    confidence:   float


class SegmentInfo(BaseModel):
    id:           int
    name:         str
    description:  str
    count:        int
    color:        str
    avg_revenue:  float
    avg_score:    float
    avg_purchases: float


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────
COLORS = ["#6c63ff", "#ff6584", "#43e97b", "#f9ca24"]

def _relabel_clusters(raw_labels: np.ndarray, data: np.ndarray) -> Dict[int, int]:
    """
    Map raw cluster IDs → business segment IDs sorted by
    mean(annual_income * spending_score) descending.
    """
    tmp = pd.DataFrame(data, columns=FEATURES)
    tmp["cluster_raw"] = raw_labels
    tmp["value_score"] = tmp["annual_income"] * tmp["spending_score"]
    order = tmp.groupby("cluster_raw")["value_score"].mean().sort_values(ascending=False).index
    return {int(old): int(new) for new, old in enumerate(order)}


def _confidence(sample_scaled: np.ndarray, raw_cluster: int) -> float:
    """Softmax-style confidence from centroid distances."""
    dists = np.linalg.norm(model.cluster_centers_ - sample_scaled, axis=1)
    inv   = 1.0 / (dists + 1e-9)
    return float(inv[raw_cluster] / inv.sum())


# ──────────────────────────────────────────────
#  Endpoints
# ──────────────────────────────────────────────


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "1.0.0",
        "model_loaded": model is not None,
        "n_customers":  len(df_customers) if df_customers is not None else 0,
    }


# ── /train ────────────────────────────────────
@app.post("/train")
def train(req: TrainRequest):
    global model, scaler, meta, df_customers

    if df_customers is None or not os.path.exists(DATA_PATH):
        # Fall back to raw customers.csv if segmented version absent
        raw_path = "customers.csv"
        if not os.path.exists(raw_path):
            raise HTTPException(
                status_code=404,
                detail="No dataset found. Upload customers.csv first via /upload."
            )
        df_customers = pd.read_csv(raw_path)

    X = df_customers[FEATURES].values
    sc = StandardScaler()
    X_scaled = sc.fit_transform(X)

    # ── Choose algorithm ──
    algo = req.algorithm.lower()
    if algo == "kmeans":
        clf = KMeans(
            n_clusters=req.n_clusters,
            init="k-means++",
            n_init=20,
            max_iter=500,
            random_state=req.random_state,
        )
        raw_labels = clf.fit_predict(X_scaled)
        inertia    = float(clf.inertia_)

    elif algo == "dbscan":
        clf = DBSCAN(eps=req.eps, min_samples=req.min_samples)
        raw_labels = clf.fit_predict(X_scaled)
        inertia    = None
        n_found    = len(set(raw_labels)) - (1 if -1 in raw_labels else 0)
        if n_found < 2:
            raise HTTPException(400, f"DBSCAN found {n_found} clusters — try adjusting eps/min_samples.")

    elif algo == "hierarchical":
        clf = AgglomerativeClustering(n_clusters=req.n_clusters, linkage="ward")
        raw_labels = clf.fit_predict(X_scaled)
        inertia    = None

    else:
        raise HTTPException(400, f"Unknown algorithm '{algo}'. Use: kmeans | dbscan | hierarchical.")

    # ── Metrics ──
    sil = float(silhouette_score(X_scaled, raw_labels))
    db  = float(davies_bouldin_score(X_scaled, raw_labels))

    # ── Relabel & persist (KMeans only for predict) ──
    label_map = _relabel_clusters(raw_labels, X)
    df_customers["segment"]      = [label_map[int(l)] if l != -1 else -1 for l in raw_labels]
    df_customers["segment_name"] = df_customers["segment"].map(SEGMENT_NAMES)
    df_customers.to_csv(DATA_PATH, index=False)

    if algo == "kmeans":
        model  = clf
        scaler = sc
        joblib.dump(model,  MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)

    meta = {
        "n_clusters":       req.n_clusters,
        "algorithm":        algo,
        "silhouette_score": round(sil, 4),
        "davies_bouldin":   round(db, 4),
        "inertia":          round(inertia, 2) if inertia else None,
        "n_samples":        len(df_customers),
        "features":         FEATURES,
        "label_map":        {str(k): v for k, v in label_map.items()},
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    return {
        "status":          "success",
        "algorithm":       algo,
        "n_clusters":      req.n_clusters,
        "silhouette_score": round(sil, 4),
        "davies_bouldin":  round(db, 4),
        "inertia":         round(inertia, 2) if inertia else None,
        "n_samples":       len(df_customers),
    }


# ── /predict ──────────────────────────────────
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if model is None or scaler is None:
        raise HTTPException(503, "Model not trained yet. POST /train first.")

    sample = np.array([[req.age, req.annual_income, req.spending_score, req.total_purchases]])
    sample_scaled = scaler.transform(sample)

    raw_cluster = int(model.predict(sample_scaled)[0])

    # Reconstruct label_map from meta (or re-derive)
    if meta.get("label_map"):
        lm = {int(k): int(v) for k, v in meta["label_map"].items()}
        segment_id = lm.get(raw_cluster, raw_cluster)
    else:
        segment_id = raw_cluster

    conf = _confidence(sample_scaled, raw_cluster)

    return PredictResponse(
        segment=      segment_id,
        segment_name= SEGMENT_NAMES.get(segment_id, f"Segment {segment_id}"),
        description=  SEGMENT_DESCRIPTIONS.get(segment_id, ""),
        confidence=   round(conf, 4),
    )


# ── /segments ─────────────────────────────────
@app.get("/segments", response_model=List[SegmentInfo])
def get_segments():
    if df_customers is None or "segment" not in df_customers.columns:
        raise HTTPException(404, "No segmented data. Run /train first.")

    results = []
    for seg_id in sorted(df_customers["segment"].unique()):
        if seg_id == -1:
            continue
        sub = df_customers[df_customers["segment"] == seg_id]
        results.append(SegmentInfo(
            id=           int(seg_id),
            name=         SEGMENT_NAMES.get(int(seg_id), f"Segment {seg_id}"),
            description=  SEGMENT_DESCRIPTIONS.get(int(seg_id), ""),
            count=        len(sub),
            color=        COLORS[int(seg_id) % len(COLORS)],
            avg_revenue=  round(float(sub["annual_income"].mean()), 1),
            avg_score=    round(float(sub["spending_score"].mean()), 1),
            avg_purchases=round(float(sub["total_purchases"].mean()), 1),
        ))
    return results


# ── /customers ────────────────────────────────
@app.get("/customers")
def get_customers(
    segment:  Optional[int] = None,
    limit:    int = 100,
    offset:   int = 0,
):
    if df_customers is None:
        raise HTTPException(404, "No customer data loaded.")

    data = df_customers.copy()
    if segment is not None:
        data = data[data["segment"] == segment]

    total  = len(data)
    subset = data.iloc[offset: offset + limit]
    return {
        "total":   total,
        "limit":   limit,
        "offset":  offset,
        "data":    subset.to_dict(orient="records"),
    }


# ── /upload ───────────────────────────────────
@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only .csv files are accepted.")

    contents = await file.read()
    try:
        uploaded_df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(422, f"Could not parse CSV: {e}")

    missing = [f for f in FEATURES if f not in uploaded_df.columns]
    if missing:
        raise HTTPException(
            422,
            f"CSV missing required columns: {missing}. "
            f"Required: {FEATURES}"
        )

    uploaded_df.to_csv("customers.csv", index=False)

    global df_customers
    df_customers = uploaded_df

    return {
        "status":   "uploaded",
        "filename": file.filename,
        "rows":     len(uploaded_df),
        "columns":  list(uploaded_df.columns),
    }


# ── /model/reset ──────────────────────────────
@app.delete("/model/reset")
def reset_model():
    global model, scaler, meta
    model = scaler = None
    meta  = {}
    for path in [MODEL_PATH, SCALER_PATH, META_PATH]:
        if os.path.exists(path):
            os.remove(path)
    return {"status": "model reset", "message": "Model cleared. Retrain to continue."}


# ── /stats ────────────────────────────────────
@app.get("/stats")
def get_stats():
    if df_customers is None:
        raise HTTPException(404, "No data loaded.")
    return {
        "total_customers": len(df_customers),
        "avg_income":      round(float(df_customers["annual_income"].mean()), 1),
        "avg_score":       round(float(df_customers["spending_score"].mean()), 1),
        "avg_purchases":   round(float(df_customers["total_purchases"].mean()), 1),
        "model_loaded":    model is not None,
        "model_meta":      meta,
    }


# ──────────────────────────────────────────────
#  Entry point (for `python main.py`)
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)