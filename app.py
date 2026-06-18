import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Retail Sales Dashboard", page_icon="Cart", layout="wide")
st.title("Retail Sales Analysis and Prediction")
st.markdown("**Thiranex Internship - Task 4 | Domain: Retail**")

@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\ashwi\Desktop\Thiranex_Task4_RetailSales\superstore.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True, format="mixed")
    df["Order Year"] = df["Order Date"].dt.year
    df["Order Month"] = df["Order Date"].dt.month
    return df

df = load_data()
model = joblib.load(r"C:\Users\ashwi\Desktop\Thiranex_Task4_RetailSales\sales_model.pkl")

tab1, tab2, tab3 = st.tabs(["EDA", "Trends", "Predict Sales"])

with tab1:
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Sales", f"${df['Sales'].sum():,.0f}")
    col3.metric("Total Profit", f"${df['Profit'].sum():,.0f}")

    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Sales by Category")
    cat_sales = df.groupby("Category")["Sales"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(7,4))
    ax.bar(cat_sales["Category"], cat_sales["Sales"], color=["#4e79a7","#f28e2b","#59a14f"])
    ax.set_title("Total Sales by Category")
    st.pyplot(fig)

    st.subheader("Profit vs Discount")
    fig2, ax2 = plt.subplots(figsize=(7,4))
    ax2.scatter(df["Discount"], df["Profit"], alpha=0.4, color="#e15759")
    ax2.set_xlabel("Discount")
    ax2.set_ylabel("Profit")
    ax2.set_title("Profit vs Discount")
    st.pyplot(fig2)

with tab2:
    st.subheader("Monthly Sales Trend")
    monthly = df.groupby(["Order Year","Order Month"])["Sales"].sum().reset_index()
    monthly["Period"] = monthly["Order Year"].astype(str) + "-" + monthly["Order Month"].astype(str).str.zfill(2)
    fig3, ax3 = plt.subplots(figsize=(12,4))
    ax3.plot(monthly["Period"], monthly["Sales"], marker="o", color="#4e79a7")
    ax3.set_xticks(range(len(monthly["Period"])))
    ax3.set_xticklabels(monthly["Period"], rotation=90)
    ax3.set_title("Monthly Sales Over Time")
    st.pyplot(fig3)

    st.subheader("Sales by Region")
    reg = df.groupby("Region")["Sales"].sum()
    fig4, ax4 = plt.subplots(figsize=(6,4))
    ax4.pie(reg.values, labels=reg.index, autopct="%1.1f%%", startangle=140)
    st.pyplot(fig4)

with tab3:
    st.subheader("Predict Sales Amount")
    st.markdown("Adjust the inputs below to predict expected sales.")

    col1, col2 = st.columns(2)
    with col1:
        quantity = st.slider("Quantity", 1, 14, 3)
        discount = st.slider("Discount", 0.0, 0.8, 0.1, step=0.05)
        profit = st.number_input("Expected Profit ($)", value=30.0)
        ship_mode = st.selectbox("Ship Mode", [0, 1, 2, 3], format_func=lambda x: ["First Class","Same Day","Second Class","Standard Class"][x])
    with col2:
        segment = st.selectbox("Segment", [0, 1, 2], format_func=lambda x: ["Consumer","Corporate","Home Office"][x])
        region = st.selectbox("Region", [0, 1, 2, 3], format_func=lambda x: ["Central","East","South","West"][x])
        category = st.selectbox("Category", [0, 1, 2], format_func=lambda x: ["Furniture","Office Supplies","Technology"][x])
        sub_cat = st.slider("Sub-Category Code", 0, 16, 4)
        year = st.selectbox("Year", [2014, 2015, 2016, 2017])
        month = st.slider("Month", 1, 12, 6)

    if st.button("Predict Sales"):
        input_data = np.array([[quantity, discount, profit, ship_mode, segment, region, category, sub_cat, year, month]])
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted Sales: ${prediction:,.2f}")
