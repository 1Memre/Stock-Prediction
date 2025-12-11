import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

# 1. Fetch Data & Reconstruct Scaler
ticker = 'BTC-USD'
print(f"Fetching data for {ticker}...")
df = yf.Ticker(ticker).history(period='5y')

# Re-calculate indicators to get the latest feature row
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

# 2. Prepare Last Sequence
look_back = 30
current_batch = scaled_data[-look_back:].reshape(1, look_back, len(features))
n_features = len(features)

# 3. Load Models
models = []
print("Loading Committee of 5...")
for i in range(5):
    try:
        models.append(load_model(f'model_{i+1}.h5', compile=False))
    except:
        pass

# 4. Recursive Forecasting (Next 365 Days)
future_days = 365
predictions = []

print(f"\nForecasting next {future_days} days...")
for i in range(future_days):
    # Ensemble Prediction
    day_preds = []
    for model in models:
        day_preds.append(model.predict(current_batch, verbose=0)[0][0])
    avg_pred = np.mean(day_preds)
    predictions.append(avg_pred)
    
    # Update Batch: Remove first day, add new prediction
    # Note: We only predicted 'Close' (idx 0). For features 1-8, using last known values (naive assumption) or rolling them is complex.
    # For short term (3-5 days), assuming other indicators stay varying slightly is acceptable, 
    # but strictly we should use the *latest* known indicators for the new row for stability.
    
    # Create new row. 
    # [Prediction, Vol, RSI, MACD...] 
    # Ideally we'd recalculate indicators, but that requires full history.
    # Approximate: Copy last row, update Close.
    new_row = current_batch[0, -1, :].copy()
    new_row[0] = avg_pred 
    
    # Reshape to (1, 1, 9) and append
    new_row_reshaped = new_row.reshape(1, 1, n_features)
    current_batch = np.append(current_batch[:, 1:, :], new_row_reshaped, axis=1)

# 5. Inverse Transform
dummy_matrix = np.zeros((len(predictions), n_features))
dummy_matrix[:, 0] = predictions
final_prices = scaler.inverse_transform(dummy_matrix)[:, 0]

print("\n--- FUTURE FORECAST ---")
for i, price in enumerate(final_prices):
    print(f"Day {i+1}: ${price:.2f}")

lowest_price = min(final_prices)
print(f"\nProjected Low: ${lowest_price:.2f}")
if final_prices[-1] > final_prices[0]:
    print("Trend: RECOVERING")
else:
    print("Trend: DROPPING")
