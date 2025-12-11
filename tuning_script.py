import math
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import itertools

# 1. Fetch Data
ticker = 'AAPL'
print(f"Fetching data for {ticker}...")
df = yf.Ticker(ticker).history(period='5y')

# 2. Features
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
dataset = df[features].values

# 3. Preprocessing (Scale once)
training_data_len = math.ceil(len(dataset) * 0.8)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# 4. Params
param_grid = {
    'look_back': [30, 60, 90],
    'units': [50, 100],
    'dense_units': [25, 50],
    'learning_rate': [0.001, 0.0005]
}
# Fixed params
dropout = 0.2
batch_size = 32

keys, values = zip(*param_grid.items())
combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

print(f"\n--- Starting Expanded Grid Search ({len(combinations)} combinations) ---")
best_loss = float('inf')
best_params = None

# Function to create sequences dynamically
def create_sequences(data, look_back):
    X, y = [], []
    target_idx = 0 
    for i in range(look_back, len(data)):
        X.append(data[i-look_back:i])
        y.append(data[i, target_idx])
    return np.array(X), np.array(y)

for i, params in enumerate(combinations):
    print(f"\nTesting Config {i+1}/{len(combinations)}: {params}")
    
    # Create Data for this look_back
    lb = params['look_back']
    train_data = scaled_data[0:training_data_len, :]
    x_train, y_train = create_sequences(train_data, lb)
    
    # Split
    split_idx = int(len(x_train) * 0.9)
    x_tr, y_tr = x_train[:split_idx], y_train[:split_idx]
    x_val, y_val = x_train[split_idx:], y_train[split_idx:]
    
    # Build Model
    model = Sequential()
    model.add(Bidirectional(LSTM(params['units'], return_sequences=True, input_shape=(x_tr.shape[1], x_tr.shape[2]))))
    model.add(Dropout(dropout))
    model.add(LSTM(params['units'], return_sequences=False))
    model.add(Dropout(dropout))
    model.add(Dense(params['dense_units']))
    model.add(Dense(1))
    
    opt = Adam(learning_rate=params['learning_rate'])
    model.compile(optimizer=opt, loss='mse')
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    history = model.fit(
        x_tr, y_tr,
        validation_data=(x_val, y_val),
        batch_size=batch_size,
        epochs=12, # Kept short
        callbacks=[early_stopping],
        verbose=0
    )
    
    final_loss = min(history.history['val_loss'])
    print(f"Result: Val Loss = {final_loss:.6f}")
    
    if final_loss < best_loss:
        best_loss = final_loss
        best_params = params
        print(f"*** NEW BEST FOUND ***")

print("\n========================================")
print("             TUNING COMPLETE            ")
print("========================================")
print(f"Best Config: {best_params}")
print(f"Best Val Loss: {best_loss:.6f}")
