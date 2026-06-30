
import streamlit as st
import numpy as np
import pandas as pd
import os
import joblib
from groq import Groq
from datetime import datetime

# ── Load models once at startup ──────────────────────────────
@st.cache_resource
def load_models():
    import tensorflow as tf
    preprocessor = joblib.load("vehicle_preprocessor.pkl")
    gmm          = joblib.load("vehicle_gmm.pkl")
    encoder      = tf.keras.models.load_model("vehicle_encoder.h5")
    return preprocessor, gmm, encoder

preprocessor, gmm, encoder = load_models()

CLUSTER_LABELS = {
    0: ("Low Risk",    "Standard Follow-up",         "Quick Close"),
    1: ("Medium Risk", "Reminder Required",           "Information-Oriented"),
    2: ("High Risk",   "Strong Confirmation Needed",  "Reassurance & Negotiation"),
}

st.set_page_config(page_title="Vehicle AI System", layout="wide")
tab1, tab2, tab3 = st.tabs(["Prediction System", "Chatbot Assistant", "File Analysis"])

# ── TAB 1: Real ML Prediction ─────────────────────────────────
with tab1:
    st.header("Vehicle AI Prediction System")
    st.caption("Powered by Autoencoder + Gaussian Mixture Model")

    col1, col2 = st.columns(2)
    with col1:
        vehicle_age   = st.slider("Vehicle Age (years)", 0, 20, 5)
        mileage       = st.number_input("Mileage", value=50000, step=1000)
        owner_count   = st.slider("Number of Previous Owners", 1, 5, 1)
        engine_hp     = st.number_input("Engine HP", value=150, step=10)
    with col2:
        condition     = st.selectbox("Condition",    ["Poor", "Fair", "Good", "Excellent"])
        fuel_type     = st.selectbox("Fuel Type",    ["Petrol", "Diesel", "Electric", "Hybrid"])
        transmission  = st.selectbox("Transmission", ["Manual", "Automatic"])
        body_type     = st.selectbox("Body Type",    ["Sedan", "SUV", "Hatchback", "Truck", "Van"])
        seller_type   = st.selectbox("Seller Type",  ["Dealer", "Private"])

    if st.button("Analyze Vehicle", type="primary"):
        condition_map  = {"Poor": 0, "Fair": 1, "Good": 2, "Excellent": 3}
        condition_score = condition_map[condition]
        mileage_per_year = mileage / (vehicle_age + 1)
        median_mileage   = 12000
        expected_mileage = vehicle_age * median_mileage
        mileage_stress   = mileage / (expected_mileage + 1)
        vehicle_wear_index = 0.5*vehicle_age + 0.3*mileage_per_year + 0.2*owner_count
        avg_price_estimate = 25000
        price_deviation_ratio = 0.0  # unknown at prediction time

        input_df = pd.DataFrame([{
            "vehicle_age":           vehicle_age,
            "mileage_per_year":      mileage_per_year,
            "price_deviation_ratio": price_deviation_ratio,
            "mileage_stress":        mileage_stress,
            "vehicle_wear_index":    vehicle_wear_index,
            "engine_hp":             engine_hp,
            "condition_score":       condition_score,
            "fuel_type":             fuel_type,
            "transmission":          transmission,
            "body_type":             body_type,
            "seller_type":           seller_type,
        }])

        # Run through the REAL pipeline
        X_processed = preprocessor.transform(input_df)
        X_encoded   = encoder.predict(X_processed, verbose=0)
        cluster     = int(gmm.predict(X_encoded)[0])
        probs       = gmm.predict_proba(X_encoded)[0]
        confidence  = float(probs.max())

        risk, action, strategy = CLUSTER_LABELS[cluster]

        st.success("Analysis Complete — powered by real ML model")
        m1, m2, m3 = st.columns(3)
        m1.metric("Cluster Assigned",   f"Cluster {cluster}")
        m2.metric("Model Confidence",   f"{confidence:.0%}")
        m3.metric("Wear Index",         f"{vehicle_wear_index:.1f}")

        st.write(f"**Risk Level:** {risk}")
        st.write(f"**Recommended Action:** {action}")
        st.write(f"**Buyer Strategy:** {strategy}")

        # Show cluster probabilities
        st.subheader("Cluster Probability Breakdown")
        prob_df = pd.DataFrame({
            "Cluster": [f"Cluster {i}" for i in range(len(probs))],
            "Probability": [round(p, 3) for p in probs]
        })
        st.bar_chart(prob_df.set_index("Cluster"))

# ── TAB 2: Groq Chatbot ───────────────────────────────────────
with tab2:
    st.header("AI Chatbot Assistant")
    st.caption("Powered by Llama 3.1 via Groq — ask anything about vehicle buying")

    # Safe API key loading — works on Streamlit Cloud (st.secrets) AND in Colab (env var)
    def get_groq_key():
        try:
            return st.secrets["GROQ_API_KEY"]
        except Exception:
            return os.environ.get("GROQ_API_KEY", "")

    api_key = get_groq_key()
    if not api_key:
        st.error('GROQ_API_KEY not found. On Streamlit Cloud: App settings → Secrets → add GROQ_API_KEY = "your-key-here"')
    else:
        client = Groq(api_key=api_key)
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        user_input = st.chat_input("Ask something about vehicles or the prediction...")
        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("assistant"):
                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[
                        {"role": "system", "content":
                         "You are a vehicle buying assistant. Help users understand vehicle risk, pricing, and buying decisions."},
                        *st.session_state.messages
                    ]
                )
                reply = response.choices[0].message.content
                st.write(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})

# ── TAB 3: File Analysis ──────────────────────────────────────
with tab3:
    st.header("File-Based Analysis")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
        st.subheader("Preview")
        st.dataframe(df.head())
        st.subheader("Column Types")
        st.write(df.dtypes)
        st.subheader("Basic Stats")
        st.dataframe(df.describe())
