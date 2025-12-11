import yfinance as yf
import pandas as pd
import numpy as np

ticker = 'SPY'
df = yf.Ticker(ticker).history(period='6mo')

# RSI
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df['RSI'] = 100 - (100 / (1 + rs))

# MACD
exp1 = df['Close'].ewm(span=12, adjust=False).mean()
exp2 = df['Close'].ewm(span=26, adjust=False).mean()
df['MACD'] = exp1 - exp2
df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

# Bollinger Bands
df['SMA_20'] = df['Close'].rolling(window=20).mean()
df['STD_20'] = df['Close'].rolling(window=20).std()
df['Upper'] = df['SMA_20'] + (df['STD_20'] * 2)
df['Lower'] = df['SMA_20'] - (df['STD_20'] * 2)

latest = df.iloc[-1]
print("--- LATEST MARKET SIGNALS ---")
print(f"Price: {latest['Close']:.2f}")
print(f"RSI (0-100): {latest['RSI']:.2f}")
print(f"MACD: {latest['MACD']:.4f}")
print(f"Signal: {latest['Signal']:.4f}")
print(f"Bollinger Upper: {latest['Upper']:.2f}")
print(f"Bollinger Lower: {latest['Lower']:.2f}")
