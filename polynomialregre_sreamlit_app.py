import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

st.set_page_config(page_title="Manufacturing Quality Prediction", page_icon="🏭", layout="wide")

st.title("🏭 Manufacturing Quality Prediction")
st.write("Polynomial Regression model (degree = 3)")

uploaded_file = st.file_uploader("Upload your manufacturing CSV dataset", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.subheader("Dataset preview")
        st.dataframe(df.head())

        if df.shape[1] < 2:
            st.error("The dataset must contain at least one input column and one target column.")
            st.stop()

        # As in your notebook: all columns except the last are features;
        # the last column is the target (Quality Rating in your dataset).
        df = df.select_dtypes(include=[np.number]).dropna()
        if df.shape[1] < 2:
            st.error("Please upload a CSV with at least two numeric columns and no missing values.")
            st.stop()

        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
        target_name = df.columns[-1]

        if len(df) < 5:
            st.error("Please upload at least 5 valid data rows.")
            st.stop()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=15
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        poly = PolynomialFeatures(degree=3)
        X_train_poly = poly.fit_transform(X_train_scaled)
        X_test_poly = poly.transform(X_test_scaled)

        regression = LinearRegression()
        regression.fit(X_train_poly, y_train)
        y_pred = regression.predict(X_test_poly)

        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        st.subheader("Model performance")
        c1, c2, c3 = st.columns(3)
        c1.metric("R² Score", f"{r2:.4f}")
        c2.metric("RMSE", f"{rmse:.4f}")
        c3.metric("MAE", f"{mae:.4f}")

        st.caption(f"Target column: {target_name} | Polynomial degree: 3 | Test size: 20%")

        st.subheader("Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(y_test, y_pred, alpha=0.6)
        ax.set_xlabel(f"Actual {target_name}")
        ax.set_ylabel(f"Predicted {target_name}")
        ax.set_title("Polynomial Regression - Actual vs Predicted")
        ax.grid(True)
        st.pyplot(fig)

        st.subheader("Predict quality rating")
        st.write("Enter values for each input feature:")
        with st.form("prediction_form"):
            input_values = {}
            cols = st.columns(2)
            for i, column in enumerate(X.columns):
                with cols[i % 2]:
                    input_values[column] = st.number_input(
                        column,
                        value=float(X[column].median()),
                        format="%.6f",
                        key=f"input_{i}"
                    )
            submitted = st.form_submit_button("Predict")

        if submitted:
            input_df = pd.DataFrame([input_values], columns=X.columns)
            input_scaled = scaler.transform(input_df)
            input_poly = poly.transform(input_scaled)
            prediction = regression.predict(input_poly)[0]
            st.success(f"Predicted {target_name}: {prediction:.4f}")

    except Exception as e:
        st.error(f"Could not process this file: {e}")
else:
    st.info("Upload the manufacturing.csv file to train the model and view predictions.")
    st.write("Your notebook uses the last CSV column as the target and all earlier numeric columns as input features.")
