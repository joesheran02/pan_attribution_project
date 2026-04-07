# 🛡️ PAN Attrition Intelligence Platform

> Machine Learning–Based Employee Attrition Prediction & Risk Scoring System  
> **Palo Alto Networks · HR Analytics · AI Internship Project 2025**

---

## 🚀 Quick Start

### 1. Clone / Download
```bash
git clone <your-repo-url>
cd attrition_app
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Locally
```bash
streamlit run app.py
```
The app opens at **http://localhost:8501**

---

## ☁️ Deploy to Streamlit Cloud (Free)

1. Push code to a **public GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New App** → Select your repo → Set `app.py` as main file
4. Click **Deploy** — live in ~2 minutes

---

## 📦 App Structure

```
attrition_app/
├── app.py              # Main application (all-in-one)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 🧭 Navigation

| Page | Description |
|------|-------------|
| 📊 Executive Dashboard | KPIs, risk distribution, key drivers |
| 🔍 Employee Risk Profiles | Individual attrition scores & radar charts |
| 🏢 Department Analytics | Dept/role aggregated risk views |
| 🤖 Model Intelligence | Model comparison, feature importance, confusion matrix |
| 🔮 What-If Simulator | Interactive scenario testing with HR interventions |

---

## 🤖 Models Used

- **Gradient Boosting Classifier** (production model, best AUC)
- **Random Forest Classifier**
- **Logistic Regression** (interpretability baseline)

---

## 📊 Dataset

The app uses a **synthetically generated** IBM HR-style dataset (1,200 employees).  
To use your own CSV, replace `generate_data()` with `pd.read_csv("your_file.csv")`.

---

## 🔧 Tech Stack

`Python` · `Streamlit` · `scikit-learn` · `Plotly` · `Pandas` · `NumPy`
