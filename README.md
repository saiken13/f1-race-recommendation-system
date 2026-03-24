# 🏎️ F1 Race Recommendation System

A machine learning system that analyzes Formula 1 race data and recommends exciting races based on statistical patterns.

## 🚀 Features

- Predict race excitement using:
  - Linear Regression
  - Random Forest
  - Ensemble Model
- Classify races as high/low interest
- Discover patterns using K-Means clustering
- Recommend similar races using:
  - Content-based similarity
  - Cluster-based grouping
  - Model-based ranking

---

## 📊 Dataset

- Source: Ergast F1 API
- Time range: 2000–2024
- Final dataset: 128 race-level records

---

## 🧠 Models Used

- Linear Regression
- Random Forest Regression
- Logistic Regression
- K-Means Clustering
- Ensemble Model

---

## 📈 Results

| Model | Test R² |
|------|--------|
| Linear Regression | 0.97 |
| Random Forest | 0.96 |
| Ensemble | **0.98** |

---

## 💡 Key Insights

- Number of drivers strongly impacts race excitement
- Variance-based features capture competitiveness
- Ensemble model improves generalization

---

## ⚙️ How to Run

```bash
pip install -r requirements.txt
python src/run_project.py