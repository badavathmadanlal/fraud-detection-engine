<div align="center">

# 🛡️ FraudShield AI — Real-Time Credit Card Fraud Detection System

*An end-to-end, low-latency machine learning inference engine and risk-auditing platform with SHAP explainability.*

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/XGBoost-EB4034?style=for-the-badge&logo=xgboost&logoColor=white" alt="XGBoost" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/SHAP-008080?style=for-the-badge&logo=python&logoColor=white" alt="SHAP" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Render-46E3B7?style=for-the-badge&logo=render&logoColor=black" alt="Render" />
</p>

<p align="center">
  <a href="https://fraud-detection-engine-zpuz.onrender.com"><b>🌐 Live App</b></a> •
  <a href="https://github.com/badavathmadanlal/fraud-detection-engine"><b>💻 GitHub Repo</b></a> •
  <a href="https://www.linkedin.com/in/badavathmadanlal/"><b>👨‍💻 Author</b></a>
</p>

</div>

---

## 🚀 Overview

**FraudShield AI** is a full-stack machine learning inference and risk-monitoring system engineered to detect fraudulent credit card transactions in real time. Built to handle extreme class imbalance (~0.17% fraud incidence), the platform combines a leak-free **SMOTE + XGBoost** classification pipeline with a **FastAPI** scoring engine, **SHAP (`TreeExplainer`)** local feature attribution, and an interactive **Streamlit** auditing dashboard.

> ⚠️ **Note:** This project is trained on the anonymized PCA-transformed European Cardholders benchmark dataset (`creditcard.csv`) for academic and portfolio demonstration.

---

## 🎯 Project Objectives

| 📌 Objective | Description |
|:---|:---|
| **Severe Imbalance Handling** | Mitigate extreme 0.17% class skew using stratified splitting and training-only SMOTE oversampling. |
| **Outlier-Resistant Scaling** | Normalize skewed transaction `Amount` and `Time` features via `RobustScaler` without data leakage. |
| **High-Recall Fraud Capture** | Maximize Precision-Recall AUC (`PR-AUC`) and recall to minimize undetected fraudulent charges. |
| **Actionable Risk Tiering** | Map raw model probabilities into operational decisions (`APPROVE`, `STEP-UP AUTH`, `BLOCK`). |
| **Transparent Explainability** | Compute real-time SHAP values per transaction so analysts understand *why* a payment was flagged. |
| **Low-Latency REST Inference** | Serve serialized model artifacts through a validated FastAPI microservice. |
| **Interactive Risk Auditing** | Provide a visual UI for live payload simulation, threshold sensitivity testing, and batch CSV scoring. |

---

## ✨ Key Features

| Module | Description |
|:---|:---|
| ⚡ **Real-Time Transaction Scorer** | Sub-second fraud probability scoring with interactive PCA feature sliders (`V4`, `V14`, `Amount`). |
| 🧠 **SHAP Feature Attribution** | Per-transaction `TreeExplainer` breakdown highlighting the top 5 risk-driving features. |
| 🚦 **3-Tier Risk Decision Engine** | Automated routing into `LOW RISK - APPROVE`, `MEDIUM RISK - STEP-UP AUTH`, and `HIGH RISK - BLOCK`. |
| 📂 **Batch CSV Audit** | Bulk transaction scoring pipeline for auditing historical or offline transaction logs. |
| 🛡️ **Strict Schema Validation** | Pydantic request validation ensuring type safety and non-negative transaction amounts. |
| 📊 **Interactive Visual Analytics** | Dynamic horizontal Plotly attribution charts illustrating positive vs. negative risk drivers. |

---

## 📈 Model Performance & Evaluation

Trained on **284,807** transactions (80/20 stratified split) using **XGBoost** (`eval_metric="aucpr"`) with `RobustScaler` and `SMOTE(sampling_strategy=0.2)` applied strictly to the training partition:

<div align="center">

| Metric | Score | Significance |
|:---|:---|:---|
| **ROC-AUC** | `0.9776` | Strong overall class separability across thresholds |
| **PR-AUC** | `0.8532` | High precision-recall performance under 0.17% fraud skew |
| **Fraud Recall (Class 1)** | `86.73%` | Captures ~87% of fraudulent transactions on unseen test data |
| **Overall Accuracy** | `99.84%` | Evaluated on 56,962 untouched test transactions |

</div>

---

## 🧭 Workflows

### ⚡ Real-Time Inference & Explainability Workflow
```text
 Incoming Transaction Payload (Time, V1–V28, Amount)
                        ↓
        Pydantic Schema Validation (/predict)
                        ↓
     RobustScaler Normalization (Time & Amount)
                        ↓
       XGBoost Probability Inference (0.0 – 1.0)
                        ↓
   Risk Tier Classification (Low / Medium / High)
                        ↓
     SHAP TreeExplainer Attribution (Top 5 Drivers)
                        ↓
    JSON Response → Streamlit Dashboard & Plotly Chart
```

### 🧪 ML Training & Serialization Workflow
```text
 Raw Dataset (creditcard.csv — 284,807 rows)
                        ↓
       Stratified 80/20 Train-Test Split
                        ↓
   Fit RobustScaler on Train → Transform Train & Test
                        ↓
      Apply SMOTE (0.2 ratio) on Train Split Only
                        ↓
    Train XGBoost Classifier (eval_metric="aucpr")
                        ↓
  Evaluate ROC-AUC, PR-AUC & Classification Report
                        ↓
  Serialize Pipeline Artifact (fraud_pipeline.joblib)
```

---

## 🛠️ Technology Stack

| Category | Technologies |
|:---|:---|
| **Machine Learning** | Python, XGBoost, Scikit-Learn, Imbalanced-Learn (SMOTE), Joblib |
| **Explainable AI (XAI)** | SHAP (`TreeExplainer`) |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend & Visualization** | Streamlit, Plotly, Pandas, NumPy |
| **Deployment & DevOps** | Render, Git, GitHub, Bash |

---

## 🏗️ System Architecture

```text
┌──────────────────────────────────────────┐
│           Streamlit Frontend             │
│  Live Transaction Scorer / Batch Audit   │
└────────────────────┬─────────────────────┘
                     │ (REST / JSON)
                     ▼
┌──────────────────────────────────────────┐
│              FastAPI Server              │
│   /health  •  /predict  •  /docs (OpenAPI)│
└────────────────────┬─────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────┐
│        Serialized Inference Pipeline     │
│  RobustScaler → XGBoost → SHAP Explainer │
└────────────────────┬─────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────┐
│        models/fraud_pipeline.joblib      │
│   Model Weights • Scaler • Feature Order │
└──────────────────────────────────────────┘
```

---

## 📂 Project Structure

```text
fraud-detection-engine/
│
├── api/
│   ├── __init__.py
│   └── main.py                 # FastAPI inference server & SHAP explainer
│
├── frontend/
│   └── app.py                  # Streamlit interactive dashboard & Plotly charts
│
├── src/
│   ├── __init__.py
│   └── train.py                # Leak-free preprocessing, SMOTE & XGBoost training
│
├── models/
│   └── fraud_pipeline.joblib   # Serialized model, scaler, threshold & metadata
│
├── data/
│   └── creditcard.csv          # Local dataset (gitignored)
│
├── start.sh                    # Dual-process startup script for Render
├── requirements.txt            # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## 📋 Project Information

| Property | Details |
|:---|:---|
| **Project Name** | FraudShield AI — Real-Time Credit Card Fraud Detection System |
| **Type** | End-to-End AI / ML Engineering Project |
| **Domain** | FinTech / Payment Security / Explainable AI |
| **ML Core** | XGBoost + SMOTE + SHAP |
| **Backend** | FastAPI + Uvicorn |
| **Frontend** | Streamlit + Plotly |
| **Deployment** | Render Cloud (`fraud-detection-engine-zpuz.onrender.com`) |

---

## ⚙️ Installation & Local Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/badavathmadanlal/fraud-detection-engine.git](https://github.com/badavathmadanlal/fraud-detection-engine.git)
cd fraud-detection-engine
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/Scripts/activate   # On Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

### 3. Train the Model Pipeline *(Optional — Pre-trained artifact included)*
Place `creditcard.csv` inside `data/` and run:
```bash
python src/train.py
```

### 4. Launch the FastAPI Backend
```bash
uvicorn api.main:app --reload --port 8000
```

### 5. Launch the Streamlit Dashboard
Open a second terminal window in the project root:
```bash
source venv/Scripts/activate
streamlit run frontend/app.py
```

---

## 🔌 API Overview

| Method | Endpoint | Description |
|:---|:---|:---|
| `GET` | `/health` | Verifies API uptime and confirms the model artifact is loaded |
| `POST` | `/predict` | Accepts 30 transaction features (`Time`, `V1`–`V28`, `Amount`) and returns fraud probability, risk tier, and top 5 SHAP drivers |
| `GET` | `/docs` | Interactive Swagger UI for testing payloads directly in the browser |

---

## ⚠️ Limitations

- **Anonymized PCA Features:** The benchmark dataset provides PCA components (`V1`–`V28`) rather than raw merchant category codes or geolocation metadata.
- **Static Decision Threshold:** Uses a default `0.50` classification cutoff; production payment gateways typically tune thresholds dynamically based on chargeback cost matrices.
- **Free-Tier Cold Starts:** Hosted on a Render free instance, which spins down after 15 minutes of inactivity (~45s initial wake-up latency).

---

## 🔮 Future Scope

- **Cost-Sensitive Threshold Optimization:** Dynamically calibrate probability cutoffs using expected financial loss vs. customer friction trade-offs.
- **Data Drift & Concept Drift Monitoring:** Integrate Evidently AI or Prometheus metrics to detect shifts in transaction distributions over time.
- **Streaming Event Ingestion:** Connect Apache Kafka or Redis Streams for high-throughput asynchronous transaction scoring.
- **Model Registry & CI/CD:** Automate retraining pipelines and artifact versioning with MLflow and GitHub Actions.

---

## 👨‍💻 Author

**Badavath Madanlal**

🎓 **B.Tech — Computer Science & Engineering**  
🏫 **National Institute of Technology, Silchar**  

[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/badavathmadanlal)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/badavathmadanlal/)

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
