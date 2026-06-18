# SCT_ML_2 — Customer Segmentation using K-Means Clustering

> **SkillCraft Technology | Machine Learning Internship | Task 02**

---

## Objective

Build a K-Means Clustering algorithm to group customers of a retail store
based on their Annual Income and Spending Score, helping businesses identify
target customer segments for marketing strategies.

---

## Dataset

**Mall Customers Dataset**
- 200 customer records
- Features: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
- Source: [Kaggle - Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

---

## Project Structure

SCT_ML_2/
├── data/
│   └── Mall_Customers.csv
├── models/
│   └── kmeans_model.pkl
├── outputs/
│   ├── plots/
│   │   ├── age_distribution.png
│   │   ├── income_distribution.png
│   │   ├── spending_distribution.png
│   │   ├── income_vs_spending.png
│   │   ├── elbow_method.png
│   │   └── customer_segments.png
│   ├── reports/
│   │   └── report.txt
│   └── clustered_customers.csv
├── src/
│   ├── explore.py
│   ├── clustering.py
│   ├── save_model.py
│   └── export_clusters.py
├── main.py
├── requirements.txt
└── README.md


---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/SCT_ML_2.git
cd SCT_ML_2

# 2. Activate virtual environment
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full pipeline
python main.py
```

---

## Pipeline Steps

| Step | File | Description |
|------|------|-------------|
| 1 | `explore.py` | Load data, EDA, distribution plots |
| 2 | `clustering.py` | Elbow method to find optimal K |
| 3 | `clustering.py` | K-Means clustering (K=5) |
| 4 | `save_model.py` | Save trained model as .pkl |
| 5 | `export_clusters.py` | Export clustered data as CSV |

---

## Results

5 distinct customer segments identified:

| Cluster | Profile | Income | Spending |
|---------|---------|--------|----------|
| 0 | Standard Customers | Mid | Mid |
| 1 | Target Customers ★ | High | High |
| 2 | Impulsive Spenders | Low | High |
| 3 | Conservative Rich | High | Low |
| 4 | Careful Spenders | Low | Low |


---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Scikit-Learn | K-Means algorithm |
| Matplotlib | Plotting |
| Seaborn | Statistical visualization |
| Joblib | Model saving |

---

## Author

**Shaik Yasin**
SkillCraft Technology — ML Internship 2026