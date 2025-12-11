import math
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# 1. Data Fetching (Same as Training)
print("------------------------------------------------")
print("STEP 1: FETCHING DATA (For Verification)")
print("------------------------------------------------")
ticker = 'AAPL'
print(f"Fetching 5 years of historical data for: {ticker}...")
df = yf.Ticker(ticker).history(period='5y')

# 2. Feature Engineering (Must match Training exactly)
print("Calculating Technical Indicators...")
def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

df['RSI'] = calculate_rsi(df['Close'])
exp1 = df['Close'].ewm(span=12, adjust=False).mean()
exp2 = df['Close'].ewm(span=26, adjust=False).mean()
df['MACD'] = exp1 - exp2
df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
df['SMA_50'] = df['Close'].rolling(window=50).mean()
df['SMA_20'] = df['Close'].rolling(window=20).mean()
df['STD_20'] = df['Close'].rolling(window=20).std()
df['Upper_Band'] = df['SMA_20'] + (df['STD_20'] * 2)
df['Lower_Band'] = df['SMA_20'] - (df['STD_20'] * 2)
high_low = df['High'] - df['Low']
high_close = np.abs(df['High'] - df['Close'].shift())
low_close = np.abs(df['Low'] - df['Close'].shift())
ranges = pd.concat([high_low, high_close, low_close], axis=1)
true_range = np.max(ranges, axis=1)
df['ATR'] = true_range.rolling(14).mean()
df = df.dropna()

features = ['Close', 'Volume', 'RSI', 'MACD', 'Signal_Line', 'SMA_50', 'Upper_Band', 'Lower_Band', 'ATR']
data = df[features]
dataset = data.values

# 3. Preprocessing
training_data_len = math.ceil(len(dataset) * 0.8)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

look_back = 30
test_data = scaled_data[training_data_len - look_back: , :]
x_test = []
y_test = dataset[training_data_len:, 0]

for i in range(look_back, len(test_data)):
    x_test.append(test_data[i-look_back:i])
x_test = np.array(x_test)

# 4. Load Models & Predict
print("\n------------------------------------------------")
print("STEP 2: LOADING SAVED MODELS (The 5 Modules)")
print("------------------------------------------------")

n_members = 5
ensemble_predictions = np.zeros((len(x_test), 1))

for i in range(n_members):
    model_name = f'model_{i+1}.h5'
    print(f"Loading {model_name}...")
    try:
        model = load_model(model_name, compile=False) # Skip compilation to avoid metric errors
        model.compile(optimizer='adam', loss='mse') # Re-compile manually
        pred = model.predict(x_test, verbose=0)
        ensemble_predictions += pred
        print(f" -> {model_name}: Prediction complete.")
    except Exception as e:
        print(f"Error loading {model_name}: {e}")

# Consensus
predictions = ensemble_predictions / n_members
print("\nEnsemble Consensus Calculated.")

# Inverse Transform
prediction_copies = np.zeros((len(predictions), len(features)))
prediction_copies[:, 0] = predictions[:, 0]
inverse_predictions = scaler.inverse_transform(prediction_copies)[:, 0]

# 5. Evaluation
valid = data[training_data_len:].copy()
valid['Predictions'] = inverse_predictions
rmse = np.sqrt(mean_squared_error(valid['Close'], valid['Predictions']))
mape = mean_absolute_percentage_error(valid['Close'], valid['Predictions'])

print("\n------------------------------------------------")
print("TEST RESULTS (Saved Models)")
print("------------------------------------------------")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2%}")

# Visual check (optional, printing last 5 days)
valid['Diff'] = valid['Predictions'] - valid['Close']
print("\nLast 5 Days Check:")
print(valid[['Close', 'Predictions', 'Diff']].tail(5))
