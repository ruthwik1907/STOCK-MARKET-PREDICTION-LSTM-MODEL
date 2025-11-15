# train_lstm.py
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import joblib
import os

# -------- SETTINGS (edit if you want) --------
# A list of tickers to train the model on. More data from different stocks
# can help create a more generalized model.
TICKERS = [
    "AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "NVDA", "JPM", "JNJ", "V", "PG",
    "UNH", "HD", "MA", "PYPL", "DIS", "ADBE", "CRM", "NFLX", "PFE", "XOM",
    "BAC", "KO", "T", "CSCO", "PEP", "INTC", "WMT", "CMCSA", "ABT", "NKE"
]
TRAIN_METHOD = "concatenate" # "concatenate" or "choose_first"
START = "2016-01-01"
END = None               # None means up to today
SEQ_LEN = 60
EPOCHS = 15              # Increase for better fit
BATCH_SIZE = 32
UNITS = 50

# --- Define output paths ---
OUTPUT_DIR = "outputs"
MODEL_NAME = os.path.join(OUTPUT_DIR, "stock_model.h5")
SCALER_NAME = os.path.join(OUTPUT_DIR, "scaler.joblib")
# --------------------------------------------

def download_data(tickers, start, end, method="concatenate"):
    """Downloads and combines stock data for multiple tickers."""
    print("Downloading data...")
    all_data = []
    for ticker in tickers:
        try:
            print(f"  - Downloading {ticker}")
            df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            if not df.empty:
                all_data.append(df[['Close']])
            else:
                print(f"    - No data for {ticker}. Skipping.")
        except Exception as e:
            print(f"    - Error downloading {ticker}: {e}. Skipping.")

    if not all_data:
        raise RuntimeError("No data downloaded for any tickers.")

    if method == "concatenate":
        print("\nConcatenating data from all tickers for training.")
        # Concatenate all 'Close' price series into one long series
        combined_df = pd.concat(all_data, ignore_index=True)
        return combined_df
    elif method == "choose_first":
        print("\nUsing data from the first successful ticker for training.")
        return all_data[0]
    else:
        raise ValueError("Invalid training method specified. Use 'concatenate' or 'choose_first'.")

def create_sequences(values, seq_len):
    """Creates sequences of data for LSTM training."""
    X, y = [], []
    for i in range(seq_len, len(values)):
        X.append(values[i-seq_len:i, 0])
        y.append(values[i, 0])
    X = np.array(X)
    y = np.array(y)
    return X.reshape(X.shape[0], X.shape[1], 1), y

def build_model(seq_len, units=50, dropout=0.2):
    """Builds the LSTM model."""
    model = Sequential()
    model.add(LSTM(units, return_sequences=True, input_shape=(seq_len, 1)))
    model.add(LSTM(units//2, return_sequences=False))
    model.add(Dropout(dropout))
    model.add(Dense(25, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    model.summary()
    return model

def main():
    """Main function to download data, train the model, and save artifacts."""
    df = download_data(TICKERS, START, END, method=TRAIN_METHOD)
    values = df['Close'].values.reshape(-1, 1).astype('float32')
    
    # --- Correctly split data before scaling to prevent data leakage ---
    split = int(len(values) * 0.9)
    train_values = values[:split]
    val_values = values[split:]
    
    print(f"\nTraining data shape: {train_values.shape}")
    print(f"Validation data shape: {val_values.shape}")

    # --- Fit the scaler ONLY on the training data ---
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_train = scaler.fit_transform(train_values)
    
    # Scale the validation data with the same scaler
    scaled_all = scaler.transform(values)
    X, y = create_sequences(scaled_all, SEQ_LEN)
    print("Prepared sequences:", X.shape, y.shape)

    # Split the scaled sequences into training and validation sets
    split = int(len(X) * 0.9)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"y_val shape: {y_val.shape}")

    # --- Build and Train Model ---
    model = build_model(SEQ_LEN, units=UNITS)
    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    print("\nTraining model...")
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[es], verbose=1)

    # --- Save Model and Scaler ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save(MODEL_NAME)
    
    # Save the scaler object using joblib for robust loading
    joblib.dump(scaler, SCALER_NAME)
    
    print(f"\n✅ Model saved to {MODEL_NAME}")
    print(f"✅ Scaler saved to {SCALER_NAME}")

if __name__ == "__main__":
    main()
