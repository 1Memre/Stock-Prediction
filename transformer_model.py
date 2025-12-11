import yfinance as yf
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization, MultiHeadAttention, Flatten, GlobalAveragePooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# Configuration
TICKER = 'BTC-USD'
LOOK_BACK = 30
EPOCHS = 50
BATCH_SIZE = 32

print(f"--- TRANSFORMER UPGRADE: {TICKER} ---")

# 1. Fetch Data
print("Fetching Data...")
df = yf.Ticker(TICKER).history(period='max')

# Indicators
def add_indicators(df):
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['STD_20'] = df['Close'].rolling(window=20).std()
    df['Upper_Band'] = df['SMA_20'] + (df['STD_20'] * 2)
    df['Lower_Band'] = df['SMA_20'] - (df['STD_20'] * 2)
    
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # ATR
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    return df.dropna()

df = add_indicators(df)
features = ['Close', 'Volume', 'RSI', 'Upper_Band', 'Lower_Band', 'ATR']
data = df[features].values

# Scaling
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Sequence Creation
x, y = [], []
for i in range(LOOK_BACK, len(scaled_data)):
    x.append(scaled_data[i-LOOK_BACK:i])
    y.append(scaled_data[i, 0]) # Predict Close

x, y = np.array(x), np.array(y)

# Train/Test Split
split = int(len(x) * 0.9)
x_train, y_train = x[:split], y[:split]
x_test, y_test = x[split:], y[split:]

# 2. Transformer Architecture
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Attention and Normalization
    x = LayerNormalization(epsilon=1e-6)(inputs)
    x = MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(x, x)
    x = Dropout(dropout)(x)
    res = x + inputs

    # Feed Forward Part
    x = LayerNormalization(epsilon=1e-6)(res)
    x = Dense(ff_dim, activation="relu")(x) # Conv1D equivalent
    x = Dropout(dropout)(x)
    x = Dense(inputs.shape[-1])(x)
    return x + res

def build_transformer_model(input_shape, head_size, num_heads, ff_dim, num_transformer_blocks, mlp_units, dropout=0, mlp_dropout=0):
    inputs = Input(shape=input_shape)
    x = inputs
    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)

    x = GlobalAveragePooling1D(data_format="channels_first")(x)
    for dim in mlp_units:
        x = Dense(dim, activation="relu")(x)
        x = Dropout(mlp_dropout)(x)
    outputs = Dense(1)(x)
    return Model(inputs, outputs)

print("Building Transformer Brain...")
input_shape = x_train.shape[1:]

model = build_transformer_model(
    input_shape,
    head_size=256,
    num_heads=4,
    ff_dim=4,
    num_transformer_blocks=4,
    mlp_units=[128],
    mlp_dropout=0.4,
    dropout=0.25,
)

model.compile(loss="mse", optimizer=Adam(learning_rate=1e-4))
model.summary()

# 3. Training
print("Training Transformer...")
callbacks = [
    EarlyStopping(patience=10, restore_best_weights=True),
    ReduceLROnPlateau(factor=0.5, patience=5)
]

history = model.fit(
    x_train, y_train,
    validation_split=0.2,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# 4. Evaluation
print("Evaluating...")
predictions = model.predict(x_test)
# Inverse Transform
dummy = np.zeros((len(predictions), len(features)))
dummy[:, 0] = predictions.flatten()
inv_pred = scaler.inverse_transform(dummy)[:, 0]

dummy_y = np.zeros((len(y_test), len(features)))
dummy_y[:, 0] = y_test
inv_y = scaler.inverse_transform(dummy_y)[:, 0]

# Metrics
mape = np.mean(np.abs((inv_y - inv_pred) / inv_y)) * 100
print(f"TRANSFORMER ACCURACY (MAPE): {mape:.2f}%")

# Save
model.save('transformer_model.keras')
print("Model Saved.")
