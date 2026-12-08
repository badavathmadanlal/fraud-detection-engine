import pandas as pd, plotly.express as px, requests, streamlit as st

API_URL = "http://127.0.0.1:8000"
st.set_page_config(page_title="FraudShield AI", page_icon="🛡️", layout="wide")
st.title("🛡️ FraudShield AI — Real-Time Transaction Risk Engine")

LEGIT = {"Time": 0.0, "V1": -1.3598, "V2": -0.0727, "V3": 2.5363, "V4": 1.3781, "V5": -0.3383, "V6": 0.4623, "V7": 0.2395, "V8": 0.0986, "V9": 0.3637, "V10": 0.0907, "V11": -0.5516, "V12": -0.6178, "V13": -0.9913, "V14": -0.3111, "V15": 1.4681, "V16": -0.4704, "V17": 0.2079, "V18": 0.0257, "V19": 0.4039, "V20": 0.2514, "V21": -0.0183, "V22": 0.2778, "V23": -0.1104, "V24": 0.0669, "V25": 0.1285, "V26": -0.1891, "V27": 0.1335, "V28": -0.0210, "Amount": 149.62}
FRAUD = {"Time": 406.0, "V1": -2.3122, "V2": 1.9519, "V3": -1.6098, "V4": 3.9979, "V5": -0.5221, "V6": -1.4265, "V7": -2.5373, "V8": 1.3916, "V9": -2.7700, "V10": -2.7722, "V11": 3.2020, "V12": -2.8999, "V13": -0.5952, "V14": -4.2892, "V15": 0.3897, "V16": -1.1407, "V17": -2.8300, "V18": -0.0168, "V19": 0.4169, "V20": 0.1269, "V21": 0.5172, "V22": -0.0350, "V23": -0.4652, "V24": 0.3201, "V25": 0.0445, "V26": 0.1778, "V27": 0.2611, "V28": -0.1432, "Amount": 0.0}

c1, c2 = st.columns([1, 1.2])
with c1:
    preset = st.radio("Load Sample:", ["Legitimate Transaction", "Fraudulent Transaction"], horizontal=True)
    base = LEGIT if preset == "Legitimate Transaction" else FRAUD
    amt = st.number_input("Amount ($)", min_value=0.0, value=float(base["Amount"]))
    v14 = st.slider("V14", -10.0, 5.0, float(base["V14"]))
    v4 = st.slider("V4", -5.0, 10.0, float(base["V4"]))
    payload = {**base, "Amount": amt, "V14": v14, "V4": v4}
    run_btn = st.button("Analyze Transaction", type="primary", use_container_width=True)

with c2:
    if run_btn:
        res = requests.post(f"{API_URL}/predict", json=payload, timeout=5).json()
        st.metric("Fraud Probability", f"{res['fraud_probability']*100:.2f}%", res["risk_level"])
        fig = px.bar(pd.DataFrame(res["top_risk_drivers"]), x="impact", y="feature", orientation="h", title="Top 5 SHAP Risk Drivers")
        st.plotly_chart(fig, use_container_width=True)
