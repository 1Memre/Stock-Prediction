import math
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt

# ------------------------------------------------
# STEP 1: FETCHING DATA (Level 1 Enriched)
# ------------------------------------------------
print("------------------------------------------------")
print("STEP 1: FETCHING DATA")
print("------------------------------------------------")
ticker = 'BTC-USD'
print(f"Fetching 5 years of historical data for: {ticker}...")
btc_data = yf.Ticker(ticker)
df = btc_data.history(period='5y')

# Fetch S&P 500 data
print(f"Fetching S&P 500 data (^GSPC)...")
sp500 = yf.Ticker("^GSPC")
sp500_df = sp500.history(period='5y')
sp500_df = sp500_df[['Close']].rename(columns={'Close': 'SP500'})

# Merge
df.index = df.index.tz_localize(None)
sp500_df.index = sp500_df.index.tz_localize(None)
df = df.join(sp500_df, rsuffix='_SP')
df['SP500'] = df['SP500'].ffill()
df = df.dropna()

# ------------------------------------------------
# STEP 2: FEATURE ENGINEERING
# ------------------------------------------------
print("Calculating Tech Indicators...")

# OBV
df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()

# VWAP (14 Day Rolling)
df['VWAP'] = (df['Close'] * df['Volume']).rolling(window=14).sum() / df['Volume'].rolling(window=14).sum()

def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

df['RSI'] = calculate_rsi(df['Close'])
df['SP500_RSI'] = calculate_rsi(df['SP500'])

# MACD
exp1 = df['Close'].ewm(span=12, adjust=False).mean()
exp2 = df['Close'].ewm(span=26, adjust=False).mean()
df['MACD'] = exp1 - exp2
df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

# Bollinger
df['SMA_20'] = df['Close'].rolling(window=20).mean()
df['STD_20'] = df['Close'].rolling(window=20).std()
df['Upper_Band'] = df['SMA_20'] + (df['STD_20'] * 2)
df['Lower_Band'] = df['SMA_20'] - (df['STD_20'] * 2)

# ATR
high_low = df['High'] - df['Low']
high_close = np.abs(df['High'] - df['Close'].shift())
low_close = np.abs(df['Low'] - df['Close'].shift())
ranges = pd.concat([high_low, high_close, low_close], axis=1)
true_range = np.max(ranges, axis=1)
df['ATR'] = true_range.rolling(14).mean()

# SMA
df['SMA_50'] = df['Close'].rolling(window=50).mean()

df = df.dropna()
features = ['Close', 'Volume', 'RSI', 'MACD', 'Signal_Line', 'SMA_50', 'Upper_Band', 'Lower_Band', 'ATR', 'SP500', 'SP500_RSI', 'OBV', 'VWAP']
data = df[features].values

# ------------------------------------------------
# STEP 3: PREPROCESSING
# ------------------------------------------------
training_data_len = math.ceil(len(data) * 0.9) # 90% Training
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

look_back = 30
target_idx = 0 # Predicting Close

def create_sequences(dataset, look_back):
    X, y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i-look_back:i])
        y.append(dataset[i, target_idx])
    return np.array(X), np.array(y)

train_data = scaled_data[0:training_data_len, :]
x_train, y_train = create_sequences(train_data, look_back)

test_data = scaled_data[training_data_len - look_back: , :]
x_test, y_test = create_sequences(test_data, look_back)

print(f"X_train shape: {x_train.shape}")
print(f"X_test shape: {x_test.shape}")

# ------------------------------------------------
# STEP 4: TRANSFORMER ARCHITECTURE
# ------------------------------------------------
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Self Attention
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(inputs, inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    # Feed Forward
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(res)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return x + res

def build_transformer_model(input_shape, head_size, num_heads, ff_dim, num_layers, dropout=0):
    inputs = layers.Input(shape=input_shape)
    x = inputs
    for _ in range(num_layers):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)

    x = layers.GlobalAveragePooling1D()(x)
    # x = layers.MLP(hidden_units=[128], dropout_rate=dropout)(x) # MLP not in older keras
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1)(x)
    return models.Model(inputs, outputs)

# ------------------------------------------------
# STEP 5: TRAINING
# ------------------------------------------------
n_members = 5
input_shape = x_train.shape[1:]

for i in range(n_members):
    print(f"\nTraining Transformer {i+1}/{n_members}...")
    
    model = build_transformer_model(
        input_shape,
        head_size=256,
        num_heads=4,
        ff_dim=4,
        num_layers=4,
        dropout=0.25 # Higher dropout for transformers
    )
    
    model.compile(
        loss="mse",
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4) # Lower LR for Transformers
    )
    
    cbs = [
        callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
    ]
    
    model.fit(
        x_train, y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=64, # Larger batch size usually better for transformers
        callbacks=cbs,
        verbose=0
    )
    
    model.save(f"transformer_model_{i+1}.keras") # Native Keras format
    print(f"Saved transformer_model_{i+1}.keras")

# Save Scaler for consistency in Bot
import joblib
joblib.dump(scaler, 'scaler.gz')
print("Saved scaler to scaler.gz")

print("\nLevel 2 Upgrade Complete.")
