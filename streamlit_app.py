# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import os
import math
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
import joblib
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

st.set_page_config(page_title="Auto-train LSTM Stock Predictor", layout="wide")
st.title("📈 Auto-train LSTM Stock Predictor")
st.write("If no trained model is present the app will train a demo LSTM (saved as `stock_model.h5`).")

# -------- Sidebar controls --------
st.sidebar.header("Settings")

# A list of tickers for the user to choose from.
TICKER_LIST = [
    "AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "NVDA", "JPM", "JNJ", "V", "PG",
    "UNH", "HD", "MA", "PYPL", "DIS", "ADBE", "CRM", "NFLX", "PFE", "XOM",
    "BAC", "KO", "T", "CSCO", "PEP", "INTC", "WMT", "CMCSA", "ABT", "NKE"
]
ticker = st.sidebar.selectbox("Ticker", TICKER_LIST, index=TICKER_LIST.index("AAPL"))
start_date = st.sidebar.date_input("Start date", value=datetime(2016, 1, 1))
end_date = st.sidebar.date_input("End date", value=datetime.today())
seq_len = st.sidebar.slider("Sequence length (days)", 20, 120, value=60, step=5)
epochs = st.sidebar.slider("Epochs (keep small for demo)", 1, 80, value=8, step=1)
batch_size = st.sidebar.selectbox("Batch size", [8, 16, 32, 64], index=2)
units = st.sidebar.slider("LSTM units", 8, 128, value=50, step=8)
retrain = st.sidebar.button("Force retrain model")
st.sidebar.markdown("---")
st.sidebar.write("Tip: Use small epochs and units for a quick demo; increase for better results.")
OUTPUT_DIR = "outputs"
MODEL_NAME = os.path.join(OUTPUT_DIR, "stock_model.h5")
SCALER_NAME = os.path.join(OUTPUT_DIR, "scaler.joblib")
os.makedirs(OUTPUT_DIR, exist_ok=True)

@st.cache_data
def download_data(ticker, start_date, end_date):
    df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
    if df.empty:
        return None
    df = df[['Close']].dropna()
    return df

def create_sequences(values, seq_len):
    X, y = [], []
    for i in range(seq_len, len(values)):
        X.append(values[i-seq_len:i, 0])
        y.append(values[i, 0])
    X = np.array(X); y = np.array(y)
    return X.reshape(X.shape[0], X.shape[1], 1), y

def build_model(seq_len, units=50, dropout=0.2):
    model = Sequential()
    model.add(LSTM(units, return_sequences=True, input_shape=(seq_len, 1)))
    model.add(LSTM(max(8, units//2), return_sequences=False))
    model.add(Dropout(dropout))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def train_and_save_model(df, seq_len, epochs, batch_size, units):
    values = df.values.astype('float32')
    scaler = MinMaxScaler(feature_range=(0,1))
    scaled = scaler.fit_transform(values)

    X, y = create_sequences(scaled, seq_len)
    if len(X) < 10:
        raise RuntimeError("Not enough data for the chosen sequence length. Increase data range or reduce seq_len.")

    # Use simple train/val split
    split = int(len(X) * 0.9)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = build_model(seq_len, units=units, dropout=0.2)
    es = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)

    # Fit with a progress indicator using callbacks is tricky inside Streamlit,
    # so we show a spinner and rely on Keras verbose.
    with st.spinner("Training model — this takes time depending on epochs and CPU..."):
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                            epochs=epochs, batch_size=batch_size, callbacks=[es], verbose=1)
    # Save model + scaler params
    model.save(MODEL_NAME)
    joblib.dump(scaler, SCALER_NAME)
    return model, scaler, history

def load_scaler_from_saved():
    """Loads a scaler object from a joblib file."""
    if not os.path.exists(SCALER_NAME):
        return None
    try:
        scaler = joblib.load(SCALER_NAME)
        return scaler
    except Exception as e:
        st.error(f"Failed to load scaler: {e}")
        return None

def predict_and_plot(model, scaler, df, seq_len):
    values = df.values.astype('float32')
    scaled = scaler.transform(values)
    X, y = create_sequences(scaled, seq_len)
    if len(X) == 0:
        st.warning("Not enough data for predictions after scaling.")
        return
    preds_scaled = model.predict(X)
    preds = scaler.inverse_transform(preds_scaled)
    y_true = scaler.inverse_transform(y.reshape(-1,1))

    # Compute metrics on last portion
    rmse = math.sqrt(mean_squared_error(y_true, preds))
    mae = mean_absolute_error(y_true, preds)

    st.subheader("Evaluation on Test portion")
    col1, col2 = st.columns(2)
    col1.metric("RMSE", f"{rmse:.4f}")
    col2.metric("MAE", f"{mae:.4f}")

    # Prepare dates for plotting
    dates = df.index[seq_len: seq_len + len(y_true)]
    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(dates, y_true.flatten(), label="Actual")
    ax.plot(dates, preds.flatten(), label="Predicted")
    ax.set_title(f"{ticker} — Actual vs Predicted (test portion)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    st.pyplot(fig)

    # Next-day single-step prediction (last seq)
    last_seq = scaled[-seq_len:]
    last_seq = last_seq.reshape(1, seq_len, 1)
    next_scaled = model.predict(last_seq)[0,0]
    next_price = scaler.inverse_transform([[next_scaled]])
    st.success(f"Next-day predicted price: {next_price[0][0]:.4f}")

# ---- Main app flow ----
df = download_data(ticker, start_date, end_date)
if df is None:
    st.error("No data found for ticker/date range. Try another ticker or expand the date range.")
    st.stop()

st.subheader("Data sample (last 10 rows)")
st.dataframe(df.tail(10))

# decide if we need to train
model_exists = os.path.exists(MODEL_NAME)
if retrain:
    model_exists = False  # force retrain

if not model_exists:
    st.info("No trained model found — training will start now (saved as 'stock_model.h5').")
    try:
        model, scaler, history = train_and_save_model(df, seq_len, epochs, batch_size, units)
        st.success("Training finished and model saved.")
    except Exception as e:
        st.error(f"Training failed: {e}")
        st.stop()
else:
    # load model and scaler
    try:
        # Pass custom_objects to help Keras deserialize the 'mse' loss function.
        model = load_model(
            MODEL_NAME,
            custom_objects={'mse': tf.keras.losses.MeanSquaredError()})
    except Exception as e:
        st.error(f"Failed to load existing model ({MODEL_NAME}): {e}")
        st.stop()
    scaler = load_scaler_from_saved()
    if scaler is None:
        st.warning("Scaler params not found — rebuilding scaler from data (may mismatch). Re-training is recommended.")
        # fallback: rebuild scaler from df
        scaler = MinMaxScaler()
        scaler.fit(df.values.reshape(-1,1))

# Show plot & predictions
predict_and_plot(model, scaler, df, seq_len)

st.markdown("---")
st.write("Notes: This demo trains a simple LSTM and is for educational/demo purposes only — not financial advice.")
