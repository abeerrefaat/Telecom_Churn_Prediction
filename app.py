from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Telecom Churn Dashboard", layout="wide")

NUM = ["tenure", "MonthlyCharges"]
CAT = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
       "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
       "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
       "Contract", "PaperlessBilling", "PaymentMethod"]
COLORS = {"No": "#8aa1b1", "Yes": "#d1495b"}


@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).parent / "df_cleaned.csv")


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    """Loads the model saved by Modeling.ipynb."""
    return joblib.load(Path(__file__).parent / "churn_model.pkl")


def churn_rate(df, col):
    rate = df.groupby(col, observed=True)["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
    fig = px.bar(rate.reset_index(name="Churn rate (%)"), x=col, y="Churn rate (%)",
                 text_auto=".1f", color_discrete_sequence=[COLORS["Yes"]])
    st.plotly_chart(fig)


def style(fig, height=290):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0))
    return fig


def overview(df):
    st.title("Telecom Churn Dashboard")
    overall = (df.Churn == "Yes").mean()
    df = filter_data(df)
    churned = df.Churn == "Yes"
    lost = df[churned].MonthlyCharges.sum()

    # Top cards: the small lines show the trend across years of tenure
    year = pd.cut(df.tenure, [-1, 12, 24, 36, 48, 60, 72], labels=False)
    g = df.assign(flag=churned, lost=df.MonthlyCharges.where(churned, 0)).groupby(year)
    gap = (churned.mean() - overall) * 100
    cards = [("Customers", f"{len(df):,}", None, g.size()),
             ("Churn rate", f"{churned.mean():.1%}",
              f"{gap:+.1f} points vs all customers" if round(gap, 1) else None, g.flag.mean() * 100),
             ("Monthly revenue", f"${df.MonthlyCharges.sum():,.0f}", None, g.MonthlyCharges.sum()),
             ("Monthly revenue lost", f"${lost:,.0f}", None, g.lost.sum())]
    for col, (label, value, delta, trend) in zip(st.columns(4), cards):
        col.metric(label, value, delta, delta_color="inverse", border=True,
                   chart_data=trend.round(1).tolist(), chart_type="area", height="stretch")
    st.caption("Card trend lines run from year 1 to year 6 of tenure.")

    left, right = st.columns(2)
    with left.container(border=True, height=390):
        st.subheader("Churn overview")
        donut, stats = st.columns([3, 2], vertical_alignment="center")
        fig = go.Figure(go.Pie(labels=["Churned", "Stayed"], hole=0.75, sort=False,
                               values=[churned.sum(), (~churned).sum()], textinfo="none",
                               marker_colors=[COLORS["Yes"], COLORS["No"]]))
        fig.add_annotation(text=f"{churned.mean():.1%}", showarrow=False, font_size=28)
        fig.update_layout(showlegend=False)
        donut.plotly_chart(style(fig, 260))
        stats.metric("Churned", f"{churned.sum():,}")
        stats.metric("Stayed", f"{(~churned).sum():,}")
    with right.container(border=True, height=390):
        st.subheader("Churn rate by tenure (months)")
        groups = pd.cut(df.tenure, [-1, 12, 24, 36, 48, 60, 72],
                        labels=["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"])
        rate = churned.groupby(groups, observed=True).mean() * 100
        fig = px.area(x=rate.index.astype(str), y=rate.values, markers=True,
                      labels={"x": "Tenure", "y": "Churn rate (%)"},
                      color_discrete_sequence=[COLORS["Yes"]])
        st.plotly_chart(style(fig))

    left, right = st.columns(2)
    with left.container(border=True, height=390):
        st.subheader("Customers by contract")
        counts = df.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
        st.plotly_chart(style(px.bar(counts, x="Contract", y="Customers", color="Churn",
                                     barmode="group", color_discrete_map=COLORS)))
    with right.container(border=True, height=390):
        st.subheader("Churn rate by payment method")
        rate = (churned.groupby(df.PaymentMethod).mean() * 100).sort_values()
        fig = px.bar(x=rate.values, y=rate.index, orientation="h", text_auto=".1f",
                     labels={"x": "Churn rate (%)", "y": ""},
                     color_discrete_sequence=[COLORS["Yes"]])
        st.plotly_chart(style(fig))

    with st.container(border=True):
        st.subheader("Customers to contact first")
        active = df[~churned].copy()
        if active.empty:
            st.info("No current customers match these filters.")
            return
        active["Risk score"] = load_model().predict_proba(active[NUM + CAT])[:, 1] * 100
        count = st.slider("Customers to show", 5, 50, 10, step=5)
        top = active.nlargest(count, "Risk score")[
            ["customerID", "Contract", "InternetService", "tenure", "MonthlyCharges", "Risk score"]]
        st.dataframe(
            top, hide_index=True,
            column_config={
                "customerID": "Customer",
                "InternetService": "Internet",
                "tenure": "Tenure (months)",
                "MonthlyCharges": st.column_config.NumberColumn("Monthly charge", format="$%.2f"),
                "Risk score": st.column_config.ProgressColumn(
                    min_value=0, max_value=100, format="%.0f%%")})
        st.download_button("Download this list", top.to_csv(index=False),
                           "customers_to_contact.csv", "text/csv", icon=":material/download:")


def filter_data(df):
    """Filters shared by the Dashboard and Insights pages. Empty means all."""
    a, b, c = st.columns(3)
    for box, label, col in [(a, "Contract", "Contract"), (b, "Internet service", "InternetService")]:
        chosen = box.multiselect(label, sorted(df[col].unique()), key=col, placeholder="All")
        if chosen:
            df = df[df[col].isin(chosen)]
    low, high = c.slider("Tenure (months)", 0, 72, (0, 72), key="months")
    df = df[df.tenure.between(low, high)]
    if df.empty:
        st.warning("No customers match these filters. Widen the filters to see results.")
        st.stop()
    return df


def insights(df):
    st.title("Churn insights")
    df = filter_data(df)
    df = df.assign(SeniorCitizen=df.SeniorCitizen.map({0: "No", 1: "Yes"}))
    charts = [("PaymentMethod", "payment method"), ("InternetService", "internet service"),
              ("TechSupport", "tech support"), ("OnlineSecurity", "online security"),
              ("SeniorCitizen", "senior citizen"), ("PaperlessBilling", "paperless billing"),
              ("Partner", "partner"), ("Dependents", "dependents")]
    for i in range(0, len(charts), 2):
        for box, (col, title) in zip(st.columns(2), charts[i:i + 2]):
            with box.container(border=True):
                st.subheader(f"Churn rate by {title}")
                churn_rate(df, col)
    for box, (col, title) in zip(st.columns(2), [("tenure", "Tenure (months)"),
                                                 ("MonthlyCharges", "Monthly charges ($)")]):
        with box.container(border=True):
            st.subheader(title)
            st.plotly_chart(px.histogram(df, x=col, color="Churn", nbins=36, barmode="overlay",
                                         color_discrete_map=COLORS, labels={col: title}))


def test_model(df):
    st.title("Test the model")
    st.write("Enter a customer's details, then select Predict.")
    model = load_model()
    x = {}

    def pick(box, label, col, options=None):
        x[col] = box.selectbox(label, options or sorted(df[col].unique()))

    a, b, c = st.columns(3)
    a.subheader("Customer")
    pick(a, "Gender", "gender")
    x["SeniorCitizen"] = int(a.selectbox("Senior citizen", ["No", "Yes"]) == "Yes")
    pick(a, "Partner", "Partner")
    pick(a, "Dependents", "Dependents")
    x["tenure"] = a.slider("Tenure (months)", 0, 72, 12)

    b.subheader("Services")
    pick(b, "Phone service", "PhoneService", ["Yes", "No"])
    pick(b, "Multiple lines", "MultipleLines",
         ["No", "Yes"] if x["PhoneService"] == "Yes" else ["No phone service"])
    pick(b, "Internet service", "InternetService")
    for col, label in [("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
                       ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
                       ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies")]:
        pick(b, label, col,
             ["No internet service"] if x["InternetService"] == "No" else ["No", "Yes"])

    c.subheader("Billing")
    pick(c, "Contract", "Contract")
    pick(c, "Paperless billing", "PaperlessBilling")
    pick(c, "Payment method", "PaymentMethod")
    x["MonthlyCharges"] = c.number_input("Monthly charges ($)", 18.0, 120.0, 70.0, 1.0)

    if st.button("Predict", type="primary"):
        score = model.predict_proba(pd.DataFrame([x])[NUM + CAT])[0, 1]
        if score >= 0.5:
            st.error("Likely to churn. Consider a retention offer.")
        else:
            st.success("Likely to stay.")
        st.metric("Churn risk score", f"{score:.0%}")
        st.progress(float(score))
        st.caption("The model uses balanced class weights, so this score ranks risk. "
                   "It is not the real-world probability of leaving.")


df = load_data()

# Keep filter choices when switching pages
for key in ["Contract", "InternetService", "months"]:
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

st.markdown("""<style>
[data-testid="stSidebar"] button {justify-content: flex-start; padding: 0.8rem 1rem;}
[data-testid="stSidebar"] button > div {justify-content: flex-start;}
[data-testid="stSidebar"] button p {font-size: 1.2rem;}
[data-testid="stSidebar"] button span[data-testid="stIconMaterial"] {font-size: 1.5rem;}
</style>""", unsafe_allow_html=True)

PAGES = {"Dashboard": (":material/dashboard:", overview),
         "Insights": (":material/bar_chart:", insights),
         "Test the model": (":material/science:", test_model)}
st.session_state.setdefault("page", "Dashboard")


def go_to(name):
    st.session_state.page = name


st.sidebar.markdown('<p style="font-size:1.35rem; font-weight:700; text-align:center; margin:0 0 0.5rem 0">Menu</p>',
                    unsafe_allow_html=True)
for name, (icon, _) in PAGES.items():
    st.sidebar.button(name, icon=icon, on_click=go_to, args=(name,), width="stretch",
                      type="secondary" if st.session_state.page == name else "tertiary")
PAGES[st.session_state.page][1](df)