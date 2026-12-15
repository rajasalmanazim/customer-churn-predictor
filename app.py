from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📞", layout="wide")

NUM = ["tenure", "MonthlyCharges", "TotalCharges"]


@st.cache_data
def load():
    df = pd.read_csv(Path(__file__).parent / "telco_churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop(columns="customerID")
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


@st.cache_resource
def train(df):
    X, y = df.drop(columns="Churn"), df["Churn"]
    cat = [c for c in X.columns if c not in NUM]
    prep = ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    model = LogisticRegression(max_iter=1000, class_weight="balanced", C=1)
    return Pipeline([("prep", prep), ("model", model)]).fit(X, y)


def risk_level(p):
    if p >= 0.60:
        return "High"
    if p >= 0.35:
        return "Medium"
    return "Low"


def suggestions(c):
    tips = []
    if c["Contract"] == "Month-to-month":
        tips.append("Offer a discount to move this customer to a 1-year or 2-year contract.")
    if c["tenure"] < 12:
        tips.append("New customer: send a welcome call and check-in during the first year.")
    if c["PaymentMethod"] == "Electronic check":
        tips.append("Encourage automatic payment (bank transfer or card) with a small bill credit.")
    if c["InternetService"] == "Fiber optic" and c["TechSupport"] == "No":
        tips.append("Offer free tech support for 3 months to fiber customers.")
    if c["OnlineSecurity"] == "No" and c["InternetService"] != "No":
        tips.append("Bundle online security as a free trial.")
    if c["MonthlyCharges"] > 80:
        tips.append("High bill: review the plan and offer a better-fitting package.")
    return tips or ["No special risk factors found. Keep up the regular service."]


df = load()
model = train(df)
defaults = {c: df[c].mode()[0] for c in df.columns if c not in NUM + ["Churn"]}

st.title("Customer Churn Predictor")
st.caption("Enter a customer's details to see their risk of leaving and ways to keep them.")

left, right = st.columns([1, 1])
with left:
    st.subheader("Customer details")
    a, b = st.columns(2)
    tenure = a.slider("Tenure (months)", 0, 72, 12)
    monthly = b.number_input("Monthly charges", 18.0, 120.0, 70.0, step=0.5)
    contract = a.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = b.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    payment = a.selectbox("Payment method", sorted(df["PaymentMethod"].unique()))
    paperless = b.selectbox("Paperless billing", ["Yes", "No"])
    tech = a.selectbox("Tech support", ["No", "Yes", "No internet service"])
    security = b.selectbox("Online security", ["No", "Yes", "No internet service"])
    senior = a.selectbox("Senior citizen", ["No", "Yes"])
    partner = b.selectbox("Has partner", ["Yes", "No"])

customer = dict(defaults)
customer.update({"tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": tenure * monthly,
                 "Contract": contract, "InternetService": internet, "PaymentMethod": payment,
                 "PaperlessBilling": paperless, "TechSupport": tech, "OnlineSecurity": security,
                 "SeniorCitizen": senior, "Partner": partner})
if internet == "No":
    for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
        customer[c] = "No internet service"

prob = model.predict_proba(pd.DataFrame([customer]))[0, 1]
level = risk_level(prob)

with right:
    st.subheader("Churn risk")
    st.metric("Probability of leaving", f"{prob * 100:.0f}%")
    {"High": st.error, "Medium": st.warning, "Low": st.success}[level](f"Risk level: {level}")
    st.progress(float(prob))
    st.subheader("Suggested actions")
    for t in suggestions(customer):
        st.write("- " + t)

st.divider()
st.subheader("Churn rate by contract (all customers)")
rate = df.groupby("Contract")["Churn"].mean().mul(100).round(1).reset_index()
st.plotly_chart(px.bar(rate, x="Contract", y="Churn", text="Churn",
                       labels={"Churn": "Churn rate (%)"}), use_container_width=True)
