# train_model.py
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Step 1: Download stock data
ticker = "AAPL"  # you can change this to any stock like 'TSLA', 'RELIANCE.NS', etc.
data = yf.download(ticker, start="2015-01-01", end="2025-01-01")
data = data[['Close']]

# Step 2: Scale and prepare data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Step 3: Prepare training data (last 60 days as one sequence)
X_train, y_train = [], []
for i in range(60, len(scaled_data)):
    X_train.append(scaled_data[i-60:i, 0])
    y_train.append(scaled_data[i, 0])
X_train, y_train = np.array(X_train), np.array(y_train)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

# Step 4: Build LSTM model
model = Sequential()
model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(25))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')

# Step 5: Train the model
print("Training the LSTM model... this may take a few minutes")
model.fit(X_train, y_train, batch_size=32, epochs=5)

# Step 6: Save the trained model
model.save("stock_model.h5")
print("✅ Model saved successfully as 'stock_model.h5'")
