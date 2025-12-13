import ccxt
import time
import pandas as pd
import numpy as np
import os
import yfinance as yf # Added for Level 1 Intelligence
import time
import pandas as pd
import numpy as np
import os
from datetime import datetime
import joblib # For loading consistent scaler
from tensorflow.keras.models import load_model
import warnings
from dotenv import load_dotenv

# Load Setup
load_dotenv()

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ---------------- CONFIGURATION ----------------
SYMBOL = 'BTC/USDT'
TIMEFRAME = '1d'  # SWITCHED TO DAILY for "Level 1" Smart Models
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
# ---------------- LOAD AI MODELS ----------------
print("Loading Level 2 Transformer Brain...")
models = []
try:
    # 1. Load Scaler
    if os.path.exists("scaler.gz"):
        scaler = joblib.load("scaler.gz")
        print(" [SUCCESS] Pre-trained Scaler Loaded.")
    else:
        print(" [ERROR] scaler.gz not found! Falling back to local scaling (Risky).")
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler(feature_range=(0, 1))
        
    # 2. Load Models
    for i in range(5):
        # Check for Transformer (.keras) first
        m_path_keras = f'transformer_model_{i+1}.keras'
        m_path_h5 = f'model_{i+1}.h5'
        
        if os.path.exists(m_path_keras):
            models.append(load_model(m_path_keras, compile=False))
            print(f"Loaded Transformer {m_path_keras}")
        elif os.path.exists(m_path_h5):
            models.append(load_model(m_path_h5, compile=False))
            print(f"Loaded Legacy LSTM {m_path_h5}")
            
except Exception as e:
    print(f"Error loading models: {e}")

if not models:
    print("CRITICAL: No models found!")
    exit()
print(f"Brain Loaded: {len(models)} Models Active.")

# ---------------- HELPER FUNCTIONS ----------------
def fetch_data():
    try:
        # 1. Fetch Crypto Data (Binance)
        bars = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=120)
        df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        # 2. Fetch S&P 500 Data (yfinance)
        # We need to match dates. Crypto has weekends, SP500 doesn't.
        # We fetch extra SP500 data to ensure coverage
        sp500 = yf.Ticker("^GSPC")
        sp500_df = sp500.history(period='1y') # Daily resolution
        sp500_df = sp500_df[['Close']].rename(columns={'Close': 'SP500'})
        
        # 3. Merge
        # Create common date column for joining
        df['date_key'] = df['timestamp'].dt.date
        sp500_df['date_key'] = sp500_df.index.date
        
        # Left join on Crypto to keep all crypto candles (including weekends)
        df = df.merge(sp500_df, on='date_key', how='left')
        
        # Forward Fill S&P 500 (carry Friday price to Sat/Sun)
        df['SP500'] = df['SP500'].ffill()
        
        # Drop temp key
        df = df.drop(columns=['date_key'])
        
        # Fallback if S&P fetch failed entirely (e.g. no internet for yf)
        if df['SP500'].isnull().all():
            print(" [WARNING] S&P 500 data missing. Faking it with 5000.")
            df['SP500'] = 5000.0
            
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
    
    # SP500 RSI (Correlation)
    delta_sp = df['SP500'].diff()
    gain_sp = (delta_sp.where(delta_sp > 0, 0)).rolling(window=14).mean()
    loss_sp = (-delta_sp.where(delta_sp < 0, 0)).rolling(window=14).mean()
    rs_sp = gain_sp / loss_sp
    df['SP500_RSI'] = 100 - (100 / (1 + rs_sp))
    
    # OBV (On-Balance Volume)
    df['OBV'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()

    # VWAP (Rolling 14 Days)
    df['VWAP'] = df.apply(lambda x: (x['close'] * x['volume']), axis=1).rolling(window=14).sum() / df['volume'].rolling(window=14).sum()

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
    
    # Volume SMA
    df['SMA_50'] = df['close'].rolling(window=50).mean()
    
    return df.dropna()

def get_ai_prediction(df):
    features = ['close', 'volume', 'RSI', 'MACD', 'Signal_Line', 'SMA_50', 'Upper_Band', 'Lower_Band', 'ATR', 'SP500', 'SP500_RSI', 'OBV', 'VWAP']
    
    # Scaling
    # Scaling using Pre-trained Scaler
    data = df[features].values
    
    # Handle Fallback if scaler is not fitted (e.g. if we fell back to fresh instance)
    try:
        scaled_data = scaler.transform(data)
    except:
        # If scaler was fresh (MinMaxScaler()), we fit_transform, but this is bad practice as discussed.
        # But for safety:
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
        
        # 1.5 CHECK NEWS SENTIMENT (The "News Eyes")
        # We only check this occasionally or every loop? Every loop is fine, it's just text.
        try:
            from sentiment_analyzer import NewsEyes
            # Re-instantiate to avoid stale state if class changes, or just keep it simple
            # Ideally instantiate outside loop, but import might need to be inside if file changed
            # For performance, let's keep it clean.
            if 'news_brain' not in locals():
                news_brain = NewsEyes()
            
            sentiment_score, _ = news_brain.analyze_sentiment()
            print(f"News Sentiment: {sentiment_score:.2f}")
            
            SENTIMENT_BLOCK = False
            if sentiment_score < -0.5:
                print(" [WARNING] BAD NEWS DETECTED! (Score < -0.5). BUYING DISABLED. [WARNING] ")
                SENTIMENT_BLOCK = True
                
        except Exception as e:
            print(f" [ERROR] News Check Failed: {e}")
            SENTIMENT_BLOCK = False
            sentiment_score = 0
            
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
            if SENTIMENT_BLOCK:
                print(" [WARNING] BUY Signal ignored due to BAD NEWS sentiment. [WARNING] ")
            elif usdt_free > 100: # Min balance check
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
