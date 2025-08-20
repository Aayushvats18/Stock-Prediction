# stock_app.py

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from keras.models import load_model
import yfinance as yf
import datetime as dt
import os

# Page config
st.set_page_config(page_title="Stock Price Predictor", layout="wide")
st.title("📈 LSTM-based Stock Price Predictor")

# Input
ticker = st.text_input("Enter Stock Ticker Symbol", "AAPL")
start_date = st.date_input("Start Date", dt.date(2010, 1, 1))
end_date = st.date_input("End Date", dt.date(2024, 12, 31))

if st.button("Predict Stock Prices"):
    # Load historical stock data
    data = yf.download(ticker, start=start_date, end=end_date)

    # ✅ Check if data is empty
    if data.empty:
        st.error("❌ No data found for the given ticker and date range. Try another symbol or adjust dates.")
    else:
        st.subheader("📊 Historical Closing Price")
        st.line_chart(data['Close'])

        # Prepare data
        df = data[['Close']]

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(df)

        training_data_len = int(len(scaled_data) * 0.70)

        if training_data_len < 100:
            st.error("❌ Not enough data points for prediction. Please select a larger date range.")
        else:
            test_data = scaled_data[training_data_len - 100:]

            def create_dataset(data, time_step=100):
                X, y = [], []
                for i in range(time_step, len(data)):
                    X.append(data[i-time_step:i, 0])
                    y.append(data[i, 0])
                return np.array(X), np.array(y)

            X_test, y_test = create_dataset(test_data)

            # ✅ Check if dataset is valid
            if X_test.size == 0 or y_test.size == 0:
                st.error("❌ Not enough data to create test dataset.")
            else:
                X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

                # Load the pre-trained model
                model_path = "keras_model.h5"
                if not os.path.exists(model_path):
                    st.error("❌ Model file not found. Make sure keras_model.h5 is in the same directory.")
                else:
                    model = load_model(model_path)

                    # Predict and inverse transform
                    predictions = model.predict(X_test)
                    predictions = scaler.inverse_transform(predictions)
                    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

                    # Plot the results
                    st.subheader("🔮 Predicted vs Actual Stock Prices")
                    fig, ax = plt.subplots()
                    ax.plot(y_test_actual, label='Actual')
                    ax.plot(predictions, label='Predicted', color='red')
                    ax.set_xlabel("Time")
                    ax.set_ylabel("Price")
                    ax.legend()
                    st.pyplot(fig)
