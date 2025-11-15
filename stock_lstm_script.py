# stock_lstm_script.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Downloads example data
ticker = "AAPL"
print("Downloading", ticker)
data = yf.download(ticker, start="2020-01-01", end="2024-12-31", progress=False)
print("Rows:", len(data))
data = data[['Close']].dropna()

# Prepare data
seq_len = 60
values = data['Close'].values.reshape(-1,1).astype('float32')
scaler = MinMaxScaler()
scaled = scaler.fit_transform(values)

X, y = [], []
for i in range(seq_len, len(scaled)):
    X.append(scaled[i-seq_len:i, 0])
    y.append(scaled[i, 0])
X = np.array(X)
y = np.array(y)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Build small LSTM
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
    LSTM(50, return_sequences=False),
    Dense(25),
    Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error')

# Train briefly
print("Training...")
model.fit(X, y, epochs=5, batch_size=32, verbose=1)

# Predict on last portion and plot
pred = model.predict(X)
pred_unscaled = scaler.inverse_transform(pred)
true_unscaled = scaler.inverse_transform(y.reshape(-1,1))

plt.figure(figsize=(10,6))
plt.plot(range(len(true_unscaled)), true_unscaled, label='Actual')
plt.plot(range(len(pred_unscaled)), pred_unscaled, label='Predicted')
plt.legend()
plt.title("LSTM Prediction (Train set)")
plt.show()
