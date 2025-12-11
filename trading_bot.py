import ccxt
import time
import pandas as pd
import numpy as np
import os
from datetime import datetime
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import warnings
from dotenv import load_dotenv

# Load Setup
load_dotenv()

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ---------------- CONFIGURATION ----------------
SYMBOL = 'BTC/USDT'
TIMEFRAME = '1h'  # Hourly checks
LIMIT = 100       # Data points to fetch
RISK_PCT = 0.95   # Use 95% of balance per trade
STOP_LOSS_PCT = 0.05 # 5% Stop Loss
PAPER_TRADING = True # Set to False for REAL MONEY

# API KEYS (Set env variables or paste here for Testnet)
API_KEY = os.getenv('BINANCE_API_KEY', 'YOUR_TESTNET_KEY')
API_SECRET = os.getenv('BINANCE_API_SECRET', 'YOUR_TESTNET_SECRET')

# ---------------- SETUP EXCHANGE ----------------
print("Connecting to Exchange...")
exchange = ccxt.binance({
    'apiKey': API_KEY,
    'secret': API_SECRET,
    'enableRateLimit': True,
    'options': {'defaultType': 'spot'} # SWITCHED TO SPOT
})

if PAPER_TRADING:
    print(" [WARNING] PAPER TRADING MODE ACTIVE (Binance Spot Testnet) [WARNING] ")
    exchange.set_sandbox_mode(True) # Native support works for Spot

# ---------------- LOAD AI MODELS ----------------
print("Loading Committee of 5...")
models = []
try:
    for i in range(5):
        m_path = f'model_{i+1}.h5'
        if os.path.exists(m_path):
            models.append(load_model(m_path, compile=False))
except Exception as e:
    print(f"Error loading models: {e}")

if not models:
    print("CRITICAL: No models found!")
    exit()
print(f"Brain Loaded: {len(models)} Models Active.")

# ---------------- HELPER FUNCTIONS ----------------
def fetch_data():
    try:
        bars = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=120)
        df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df
    except Exception as e:
        print(f"Data Fetch Error: {e}")
        return None

def add_indicators(df):
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # Bollinger
    df['SMA_20'] = df['close'].rolling(window=20).mean()
    df['STD_20'] = df['close'].rolling(window=20).std()
    df['Upper_Band'] = df['SMA_20'] + (df['STD_20'] * 2)
    df['Lower_Band'] = df['SMA_20'] - (df['STD_20'] * 2)
    
    # ATR
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    
    # Volume SMA (using close SMA as proxy features list expects SMA_50)
    df['SMA_50'] = df['close'].rolling(window=50).mean()
    
    return df.dropna()

def get_ai_prediction(df):
    features = ['close', 'volume', 'RSI', 'MACD', 'Signal_Line', 'SMA_50', 'Upper_Band', 'Lower_Band', 'ATR']
    
    # Scaling
    data = df[features].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    # Last Sequence
    look_back = 30
    if len(scaled_data) < look_back: return None
    
    seq = scaled_data[-look_back:].reshape(1, look_back, len(features))
    
    # Ensemble Vote
    preds = [model.predict(seq, verbose=0)[0][0] for model in models]
    avg_pred_scaled = np.mean(preds)
    
    # Inverse
    dummy = np.zeros((1, len(features)))
    dummy[0, 0] = avg_pred_scaled
    price_pred = scaler.inverse_transform(dummy)[0, 0]
    
    return price_pred

def log_trade(action, price, pred, balance):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"{timestamp},{action},{price},{pred},{balance}\n"
    with open("trade_log.csv", "a") as f:
        f.write(log_entry)
    print(f"Logged: {log_entry.strip()}")

# ---------------- CONFIG HANDLER ----------------
import json
def get_bot_config():
    try:
        with open("bot_config.json", "r") as f:
            return json.load(f)
    except:
        return {"risk_tolerance": 50}

# ---------------- MAIN LOOP ----------------
print("\n--- BOT STARTED ---")
print("Waiting for next Cycle...")

# Mock State for Paper Trading without API Keys
position = 0
balance = 10000.0 # Virtual USDT

while True:
    try:
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Waking up...")
        
        # 0. Reload Config
        config = get_bot_config()
        risk_tol = config.get("risk_tolerance", 50)
        
        # Map Risk (1-100) to Threshold (1.5% - 0.1%)
        # Low Risk (0) -> High Threshold (1.5%)
        # High Risk (100) -> Low Threshold (0.1%)
        # Formula: 1.5 - ((1.5 - 0.1) * (risk / 100))
        threshold_pct = 1.5 - (1.4 * (risk_tol / 100))
        threshold_pct = max(0.1, threshold_pct) # Cap flow
        
        print(f"Risk Tolerance: {risk_tol}/100 | Threshold: +/- {threshold_pct:.2f}%")
        
        # 1. Get Data
        df = fetch_data()
        if df is None:
            time.sleep(60)
            continue
            
        current_price = df['close'].iloc[-1]
        
        # 2. Ask AI
        df = add_indicators(df)
        predicted_price = get_ai_prediction(df)
        
        if not predicted_price:
            print("Not enough data.")
            continue
            
        print(f"Current: ${current_price:.2f} | AI Forecast: ${predicted_price:.2f}")
        
        # 3. Decision Logic - REAL EXECUTION
        # Fetch Real Balance
        bal = exchange.fetch_balance()
        usdt_free = bal['USDT']['free']
        
        # Dynamic Thresholds
        buy_threshold = current_price * (1 + (threshold_pct / 100))
        sell_threshold = current_price * (1 - (threshold_pct / 100))
        
        # BUY LOGIC
        if predicted_price > buy_threshold:
            if usdt_free > 100: # Min balance check
                print(f"Signal: BUY (Pred: {predicted_price:.2f} > Threshold: {buy_threshold:.2f})")
                # Calculate quantity (95% of balance)
                amount_usdt = usdt_free * RISK_PCT
                amount_btc = amount_usdt / current_price
                
                # Execute
                order = exchange.create_market_buy_order(SYMBOL, amount_btc)
                print(f" [SUCCESS] ORDER SENT: Bought {amount_btc:.4f} BTC. ID: {order['id']}")
                log_trade("BUY", current_price, predicted_price, usdt_free)
        
        # SELL LOGIC
        elif predicted_price < sell_threshold:
            # Check BTC balance
            btc_free = bal['BTC']['free']
            if btc_free > 0.001: # Check if we have coin
                print(f"Signal: SELL (Pred: {predicted_price:.2f} < Threshold: {sell_threshold:.2f})")
                
                # Execute
                order = exchange.create_market_sell_order(SYMBOL, btc_free)
                print(f" [ERROR] ORDER SENT: Sold {btc_free:.4f} BTC. ID: {order['id']}")
                log_trade("SELL", current_price, predicted_price, usdt_free)
        
        else:
            print(f"HOLD. Need > {threshold_pct:.2f}% move.")
            
        # Sleep
        print("Sleeping for 60 seconds...")
        time.sleep(60)
        
    except KeyboardInterrupt:
        print("Bot Stopped.")
        break
    except Exception as e:
        print(f"Error in Loop: {e}")
        time.sleep(60)
