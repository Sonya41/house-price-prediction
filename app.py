import streamlit as st
import pickle
import pandas as pd
import plotly.express as px
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="House Price App", layout="wide")

st.title("🏠 Прогноз вартості житла")

# ЗАВАНТАЖЕННЯ
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")
    return df[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'SalePrice']].dropna()

df = load_data()
model = pickle.load(open("model.pkl", "rb"))

# ДАНІ ДЛЯ МЕТРИК
X = df[['GrLivArea', 'BedroomAbvGr', 'FullBath']]
y = df['SalePrice']
y_pred = model.predict(X)

mae = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)

# SIDEBAR
st.sidebar.header("Ввід параметрів")

area = st.sidebar.slider("Площа (sq ft)", 500, 5000, 1500)
bedrooms = st.sidebar.slider("Спальні", 1, 10, 3)
bathrooms = st.sidebar.slider("Ванні", 1, 5, 2)

# ГРАФІК (Plotly)
st.subheader("📊 Візуалізація")

fig = px.scatter(
    df,
    x="GrLivArea",
    y="SalePrice",
    color="BedroomAbvGr",
    labels={"GrLivArea": "Площа", "SalePrice": "Ціна"},
    title="Розподіл цін залежно від площі"
)

st.plotly_chart(fig, use_container_width=True)

# МЕТРИКИ ТА ПЕРЕДБАЧЕННЯ
col_m, col_p = st.columns([1, 1])

with col_m:
    st.subheader("📈 Метрики моделі")
    c1, c2 = st.columns(2)
    c1.metric("MAE (Помилка)", f"${mae:,.0f}")
    c2.metric("R² (Точність)", f"{r2:.2f}")

with col_p:
    st.subheader("🔮 Передбачення")
    if st.button("Розрахувати ціну"):
        input_df = pd.DataFrame([[area, bedrooms, bathrooms]], 
                                columns=['GrLivArea', 'BedroomAbvGr', 'FullBath'])
        prediction = model.predict(input_df)
        st.success(f"Оцінена вартість: **${prediction[0]:,.2f}**")