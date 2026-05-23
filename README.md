# SegmentIQ

SegmentIQ is an AI-powered customer segmentation and analytics dashboard designed to help businesses understand customer behavior using Machine Learning techniques. The project groups customers into meaningful segments based on factors like income, spending score, age, and purchase history.

The system uses clustering algorithms such as K-Means, DBSCAN, and Hierarchical Clustering to identify different customer categories like Premium Loyalists, At-Risk Customers, New Potentials, and Bargain Hunters.

The project includes a modern interactive dashboard where users can visualize customer insights, segment distribution, revenue analysis, and prediction results through dynamic charts and graphs. It also provides a prediction system that can classify a new customer into a segment based on their details.

SegmentIQ is built using FastAPI for the backend, Scikit-learn for Machine Learning, and HTML, CSS, JavaScript, and Chart.js for the frontend interface.

## Key Features

* Customer segmentation using Machine Learning
* Interactive analytics dashboard
* Customer segment prediction
* CSV dataset upload support
* Real-time charts and visualizations
* FastAPI REST API integration
* Responsive modern UI

## Technologies Used

* FastAPI
* Python
* Scikit-learn
* Pandas
* NumPy
* HTML
* CSS
* 
# Features

* Modern responsive dashboard UI
* FastAPI backend integration
* Customer segmentation using Machine Learning
* K-Means, DBSCAN, and Hierarchical clustering
* Interactive charts using Chart.js
* Customer prediction system
* CSV dataset upload support
* REST API explorer
* Model training and evaluation
* Real-time statistics dashboard







# Dataset Format

The uploaded CSV file must contain:

| Column Name     | Description            |
| --------------- | ---------------------- |
| age             | Customer age           |
| annual_income   | Annual income in k$    |
| spending_score  | Spending score (1–100) |
| total_purchases | Total purchases        |


# Machine Learning Algorithms

SegmentIQ supports:

* K-Means Clustering
* DBSCAN Clustering
* Hierarchical Clustering

Evaluation Metrics:

* Silhouette Score
* Davies-Bouldin Score
* Inertia

---

# Customer Segments

| Segment           | Description                   |
| ----------------- | ----------------------------- |
| Premium Loyalists | High-value frequent customers |
| At-Risk Churners  | Customers likely to leave     |
| New Potentials    | Recently acquired customers   |
| Bargain Hunters   | Price-sensitive customers     |

---

# Frontend Features

* Animated dashboard
* Dynamic charts
* Segment visualization
* Prediction UI
* API explorer
* Dark premium theme
* Responsive design

---

# Future Improvements

* Authentication system
* PostgreSQL database integration
* Real-time analytics
* Advanced ML models
* Docker deployment
* Cloud deployment
* User management system

---

# Author

Developed by Erra

---


* JavaScript
* Chart.js
