import yfinance as yf
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import os

# Configuration
INITIAL_CAPITAL = 10000.0
commission = 0.001 # 0.1% per trade

print("Loading AI Committee...")
models = []
for i in range(5):
    try:
        models.append(load_model(f'model_{i+1}.h5', compile=False))
    except:
        pass

if not models:
    print("Error: No models found.")
    exit()

print(f"Loaded {len(models)} models.")

# Fetch Data
ticker = 'BTC-USD'
print(f"Fetching data for {ticker}...")
df = yf.Ticker(ticker).history(period='3mo')

# Indicators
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
data = df[features].values
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Backtest Loop
balance = INITIAL_CAPITAL
position = 0 # Amount of BTC
look_back = 30
trades = 0

print("\n--- STARTING SIMULATION (Last ~60 Days) ---")
print(f"Initial Balance: ${balance:.2f}")

for i in range(look_back, len(df)-1):
    # Prepare Input
    seq = scaled_data[i-look_back:i].reshape(1, look_back, len(features))
    
    # Predict
    preds = [model.predict(seq, verbose=0)[0][0] for model in models]
    avg_pred_scaled = np.mean(preds)
    
    # Inverse Transform Prediction (Complex because scaler expects 9 cols)
    dummy = np.zeros((1, len(features)))
    dummy[0, 0] = avg_pred_scaled
    predicted_price = scaler.inverse_transform(dummy)[0, 0]
    
    current_price = df['Close'].iloc[i]
    actual_next_price = df['Close'].iloc[i+1]
    date = df.index[i].date()
    
    # Strategy
    # BUY if Predicted > Current + 1%
    # SELL if Predicted < Current - 1%
    
    action = "HOLD"
    if predicted_price > current_price * 1.01:
        if position == 0:
            action = "BUY"
            # Buy Max
            amount_to_buy = (balance * 0.99) / current_price # Leave buffer for fees
            cost = amount_to_buy * current_price
            fee = cost * commission
            balance -= (cost + fee)
            position += amount_to_buy
            trades += 1
            print(f"[{date}] BUY  @ ${current_price:.2f} | Pred: ${predicted_price:.2f}")
            
    elif predicted_price < current_price * 0.99:
        if position > 0:
            action = "SELL"
            revenue = position * current_price
            fee = revenue * commission
            balance += (revenue - fee)
            position = 0
            trades += 1
            print(f"[{date}] SELL @ ${current_price:.2f} | Pred: ${predicted_price:.2f} | Balance: ${balance:.2f}")

# Final liquidation
if position > 0:
    revenue = position * df['Close'].iloc[-1]
    balance += revenue
    print(f"Liquidation @ ${df['Close'].iloc[-1]:.2f}")

print("\n--- RESULTS ---")
profit = balance - INITIAL_CAPITAL
roi = (profit / INITIAL_CAPITAL) * 100

print(f"Final Balance: ${balance:.2f}")
print(f"Total Profit:  ${profit:.2f}")
print(f"ROI:           {roi:.2f}%")
print(f"Total Trades:  {trades}")
