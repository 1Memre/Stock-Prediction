import math
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# 1. Data Fetching
print("------------------------------------------------")
print("STEP 1: FETCHING DATA")
print("------------------------------------------------")
ticker = 'BTC-USD'
print(f"Fetching 5 years of historical data for: {ticker}...")
btc_data = yf.Ticker(ticker)
df = btc_data.history(period='5y')
print(f"BTC Data fetched. Rows: {len(df)}")

# Fetch S&P 500 data
print(f"Fetching S&P 500 data (^GSPC)...")
sp500 = yf.Ticker("^GSPC")
sp500_df = sp500.history(period='5y')
sp500_df = sp500_df[['Close']].rename(columns={'Close': 'SP500'})

# Remove timezones to ensure join works
df.index = df.index.tz_localize(None)
sp500_df.index = sp500_df.index.tz_localize(None)

# Merge (Inner join to match dates)
# Note: Crypto trades 24/7, SP500 only weekdays. Forward fill SP500 to weekend dates?
# For simplicity, we'll join using 'outer' first to keep all crypto dates, then ffill sp500, then dropna if needed (but we want to keep weekends for crypto)
# Actually, if we do inner join we lose weekends. We DON'T want to lose weekends for crypto bot.
# Strategy: Left Join on Crypto Data.
df = df.join(sp500_df, rsuffix='_SP')
df['SP500'] = df['SP500'].ffill() # Forward fill Friday's price to Sat/Sun
df = df.dropna()
print(f"Data merged. Rows: {len(df)}")

# 2. Feature Engineering (Technical Indicators)
print("\n------------------------------------------------")
print("STEP 2: FEATURE ENGINEERING")
print("------------------------------------------------")
print("Calculating RSI, MACD, OBV, VWAP, Bollinger Bands, and ATR...")

# OBV (On-Balance Volume)
df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()

# VWAP (Volume Weighted Average Price)
# VWAP is usually intraday, but for daily it's cumulative from start or rolling?
# We'll use a Rolling VWAP (30 day) to be useful for shorter term context vs long term trend
v = df['Volume'].values
p = df['Close'].values
df['VWAP'] = df.apply(lambda x: (x['Close'] * x['Volume']), axis=1).rolling(window=14).sum() / df['Volume'].rolling(window=14).sum()

# Calculate RSI
def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

df['RSI'] = calculate_rsi(df['Close'])
df['SP500_RSI'] = calculate_rsi(df['SP500']) # Correlation Indicator

# Calculate MACD
exp1 = df['Close'].ewm(span=12, adjust=False).mean()
exp2 = df['Close'].ewm(span=26, adjust=False).mean()
df['MACD'] = exp1 - exp2
df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

# Moving Averages
df['SMA_50'] = df['Close'].rolling(window=50).mean()

# Bollinger Bands
df['SMA_20'] = df['Close'].rolling(window=20).mean()
df['STD_20'] = df['Close'].rolling(window=20).std()
df['Upper_Band'] = df['SMA_20'] + (df['STD_20'] * 2)
df['Lower_Band'] = df['SMA_20'] - (df['STD_20'] * 2)

# ATR (Average True Range)
high_low = df['High'] - df['Low']
high_close = np.abs(df['High'] - df['Close'].shift())
low_close = np.abs(df['Low'] - df['Close'].shift())
ranges = pd.concat([high_low, high_close, low_close], axis=1)
true_range = np.max(ranges, axis=1)
df['ATR'] = true_range.rolling(14).mean()

# Drop NaN values created by indicators
df = df.dropna()
print(f"Features created. Data shape after cleanup: {df.shape}")

# Select Features
features = ['Close', 'Volume', 'RSI', 'MACD', 'Signal_Line', 'SMA_50', 'Upper_Band', 'Lower_Band', 'ATR', 'SP500', 'SP500_RSI', 'OBV', 'VWAP']
data = df[features]
dataset = data.values

# 3. Preprocessing and Scaling
print("\n------------------------------------------------")
print("STEP 3: PREPROCESSING")
print("------------------------------------------------")
training_data_len = math.ceil(len(dataset) * 0.8)
print(f"Training samples: {training_data_len}")

print("Normalizing data to range [0, 1]...")
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# 4. Create Time Sequences
print(f"Creating time sequences (Look-back: 30 days)...") # Tuned
train_data = scaled_data[0:training_data_len, :]

x_train = []
y_train = []
look_back = 30 # Tuned from 60 -> 30

# We are predicting 'Close' which is at index 0
target_idx = 0 

for i in range(look_back, len(train_data)):
    x_train.append(train_data[i-look_back:i]) # Use all features
    y_train.append(train_data[i, target_idx])
    
x_train, y_train = np.array(x_train), np.array(y_train)
# Input shape: [samples, time steps, features]
print(f"Traing set shape: X={x_train.shape}, y={y_train.shape}")

# 5. Ensemble Training (Committee of 5)
print("\n------------------------------------------------")
print("STEP 4: ENSEMBLE TRAINING (Committee of 5)")
print("------------------------------------------------")
from tensorflow.keras.optimizers import Adam

# Prepare Test Data beforehand for prediction during loop
test_data = scaled_data[training_data_len - look_back: , :]
x_test = []
for i in range(look_back, len(test_data)):
    x_test.append(test_data[i-look_back:i])
x_test = np.array(x_test)

n_members = 5
ensemble_predictions = np.zeros((len(x_test), 1))

# Split training data for validation
split_idx = int(len(x_train) * 0.9)
x_tr, y_tr = x_train[:split_idx], y_train[:split_idx]
x_val, y_val = x_train[split_idx:], y_train[split_idx:]

for i in range(n_members):
    print(f"\nTraining Model {i+1}/{n_members}...")
    
    # Build Model (Fresh random initialization each time)
    model = Sequential()
    model.add(Bidirectional(LSTM(100, return_sequences=True, input_shape=(x_tr.shape[1], x_tr.shape[2]))))
    model.add(Dropout(0.2))
    model.add(LSTM(100, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(25))
    model.add(Dense(1))

    opt = Adam(learning_rate=0.001)
    model.compile(optimizer=opt, loss='mse')

    # Callbacks
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=0)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001, verbose=0)

    # Train
    model.fit(
        x_tr, y_tr, 
        validation_data=(x_val, y_val),
        batch_size=32,
        epochs=50, 
        callbacks=[early_stopping, reduce_lr],
        verbose=0 # Silence individual epoch logs
    )
    
    # Predict
    pred = model.predict(x_test, verbose=0)
    ensemble_predictions += pred
    
    # Save Model
    model_filename = f'model_{i+1}.h5'
    model.save(model_filename)
    print(f"Model {i+1} saved to {model_filename} and prediction complete.")

# Average the predictions
predictions = ensemble_predictions / n_members
print("\nEnsemble Averaging Complete.")

# Inverse transform predictions
prediction_copies = np.zeros((len(predictions), len(features)))
prediction_copies[:, 0] = predictions[:, 0]
inverse_predictions = scaler.inverse_transform(prediction_copies)[:, 0]

# 8. Evaluation & Output Numbers
print("\n------------------------------------------------")
print("STEP 7: EVALUATION & RESULTS")
print("------------------------------------------------")
valid = data[training_data_len:].copy()
valid['Predictions'] = inverse_predictions

# Calculate Metrics
rmse = np.sqrt(mean_squared_error(valid['Close'], valid['Predictions']))
mape = mean_absolute_percentage_error(valid['Close'], valid['Predictions'])

print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"Mean Absolute Percentage Error (MAPE): {mape:.2%}")

print("\nLast 10 Days - Actual vs Predicted:")
print(valid[['Close', 'Predictions']].tail(10))

# 8. Visualization
print("\n------------------------------------------------")
print("STEP 8: VISUALIZATION")
print("------------------------------------------------")
import matplotlib.pyplot as plt

# Create plot
plt.figure(figsize=(16,8))
plt.title(f'{ticker} Stock Price Prediction (Ensemble Model - 5 Members)')
plt.xlabel('Date', fontsize=18)
plt.ylabel('Close Price USD ($)', fontsize=18)
train = data[:training_data_len] # Re-define train for plotting
plt.plot(train['Close'], label='Train Data')
plt.plot(valid['Close'], label='Actual Price')
plt.plot(valid['Predictions'], label='Predicted Price')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.5)


plot_filename = 'prediction_plot.png'
plt.savefig(plot_filename)
print(f"Plot saved to {plot_filename}")
# plt.show()


print("\n------------------------------------------------")
print("STEP 8: NUMERICAL OUTPUT")
print("------------------------------------------------")


pd.set_option('display.max_rows', None)
pd.set_option('display.float_format', '{:.2f}'.format)


valid['Difference'] = valid['Predictions'] - valid['Close']
valid['Error_%'] = (valid['Difference'].abs() / valid['Close']) * 100

print(f"\nTraining Complete for {ticker}.")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2%}")

print("\n--- Detailed Prediction Table (Last 30 Days) ---")
print(valid[['Close', 'Predictions', 'Difference', 'Error_%']].tail(30))


csv_filename = f'{ticker}_predictions.csv'
valid.to_csv(csv_filename)
print(f"\n[INFO] Full results saved to: {csv_filename}")
print("Enhanced model for training and prediction complete.")
