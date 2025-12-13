from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import yfinance as yf
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import os

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def add_indicators(df):
    # RSI
    delta = df['Close'].diff()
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
    df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()

    # VWAP (Rolling 14 Days) - Vectorized for speed
    # df.apply lambda is slow. Using vector op.
    df['VWAP'] = (df['Close'] * df['Volume']).rolling(window=14).sum() / df['Volume'].rolling(window=14).sum()

    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

    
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
    
   
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    return df.dropna()

@app.get("/api/history")
def get_history():
    # Fetch 1 year of data for the chart
    ticker = 'BTC-USD'
    df = yf.Ticker(ticker).history(period='1y')
    
    # Fetch SP500 purely for indicator calc (needed for add_indicators)
    sp500 = yf.Ticker("^GSPC").history(period='1y')
    sp500 = sp500[['Close']].rename(columns={'Close': 'SP500'})
    
    # Merge
    # Ensure timezone match (yfinance daily is usually tz-naive but check)
    df.index = df.index.tz_localize(None)
    sp500.index = sp500.index.tz_localize(None)
    df = df.join(sp500, rsuffix='_SP')
    df['SP500'] = df['SP500'].ffill()
    df['SP500'] = df['SP500'].fillna(method='bfill') # Fill Start if needed
    
    df = add_indicators(df)
    
   
    chart_data = []
    for date, row in df.iterrows():
        chart_data.append({
            'time': date.strftime('%Y-%m-%d'),
            'open': row['Open'],
            'high': row['High'],
            'low': row['Low'],
            'close': row['Close']
        })
    return chart_data

# Load Models (Global Scope - Startup)
print("Loading AI Models... Please wait...")
models = []
try:
    # 1. Load Scaler
    if os.path.exists("scaler.gz"):
        scaler = joblib.load("scaler.gz")
        print(" [SUCCESS] Pre-trained Scaler Loaded.")
    else:
        print(" [ERROR] scaler.gz not found! Falling back to local scaling.")
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler(feature_range=(0, 1))

    # 2. Load Models
    for i in range(5):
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

print(f"Server Ready. {len(models)} models active.")

@app.get("/api/forecast")
def get_forecast():
    if not models:
        raise HTTPException(status_code=500, detail="Models not loaded.")

    # Prepare Data
    # Prepare Data
    ticker = 'BTC-USD'
    df = yf.Ticker(ticker).history(period='1y') # Need 1y for indicators to warm up
    
    # Fetch SP500
    sp500 = yf.Ticker("^GSPC").history(period='1y')
    sp500 = sp500[['Close']].rename(columns={'Close': 'SP500'})
    
    # Merge
    df.index = df.index.tz_localize(None)
    sp500.index = sp500.index.tz_localize(None)
    df = df.join(sp500, rsuffix='_SP')
    df['SP500'] = df['SP500'].ffill()
    df['SP500'] = df['SP500'].fillna(method='bfill')
    
    df = add_indicators(df)
    
    features = ['Close', 'Volume', 'RSI', 'MACD', 'Signal_Line', 'SMA_50', 'Upper_Band', 'Lower_Band', 'ATR', 'SP500', 'SP500_RSI', 'OBV', 'VWAP']
    data = df[features].values
    
    # Use Pre-trained Scaler
    try:
        scaled_data = scaler.transform(data)
    except:
        scaled_data = scaler.fit_transform(data)

    # Last Sequence
    look_back = 30
    current_batch = scaled_data[-look_back:].reshape(1, look_back, len(features))
    
    # Forecast Next 7 Days
    future_days = 7
    predictions = []
    
    for _ in range(future_days):
        day_preds = [model.predict(current_batch, verbose=0)[0][0] for model in models]
        avg_pred = np.mean(day_preds)
        predictions.append(avg_pred)
        
        # Update Batch (Approximate)
        new_row = current_batch[0, -1, :].copy()
        new_row[0] = avg_pred
        new_row_reshaped = new_row.reshape(1, 1, len(features))
        current_batch = np.append(current_batch[:, 1:, :], new_row_reshaped, axis=1)

    # Inverse
    dummy = np.zeros((len(predictions), len(features)))
    dummy[:, 0] = predictions
    final_prices = scaler.inverse_transform(dummy)[:, 0]
    
    # Signal Logic
    current_price = df['Close'].iloc[-1]
    predicted_price = final_prices[0] # Next day
    
    # --- RISK CALCULATION ---
    # 1. Volatility Risk (ATR relative to Price)
    atr = df['ATR'].iloc[-1]
    volatility_risk = (atr / current_price) * 100 * 10 # Scale up (e.g. 2% swing -> 20 risk)
    
    # 2. Uncertainty Risk (Model disagreement)
    # day_preds is already the predictions for day 1
    model_std = np.std(day_preds)
    uncertainty_risk = (model_std / current_price) * 100 * 50 # Scale up
    
    # Combined Score (0-100)
    raw_risk = volatility_risk + uncertainty_risk
    risk_score = min(max(raw_risk, 1), 100) # Clamp 1-100
    
    signal = "HOLD"
    if predicted_price > current_price * 1.01: signal = "BUY"
    elif predicted_price < current_price * 0.99: signal = "SELL"

    return {
        "current_price": current_price,
        "forecast": final_prices.tolist(),
        "signal": signal,
        "rsi": df['RSI'].iloc[-1],
        "risk_score": int(risk_score)
    }

# --- SETTINGS API ---
from pydantic import BaseModel

class Settings(BaseModel):
    risk_tolerance: int

@app.get("/api/settings")
def get_settings():
    try:
        if os.path.exists("bot_config.json"):
            with open("bot_config.json", "r") as f:
                return json.load(f)
        return {"risk_tolerance": 50}
    except Exception as e:
        return {"error": str(e)}

@app.post("/api/settings")
def save_settings(settings: Settings):
    try:
        # Load existing to preserve other keys
        current = get_settings()
        if "error" in current: current = {}
        
        current['risk_tolerance'] = settings.risk_tolerance
        
        with open("bot_config.json", "w") as f:
            json.dump(current, f, indent=4)
        return {"status": "saved", "risk_tolerance": settings.risk_tolerance}
    except Exception as e:
        return {"error": str(e)}

# --- NEWS SENTIMENT API ---
from .sentiment_analyzer import NewsEyes
news_brain = NewsEyes()

@app.get("/api/sentiment")
def get_sentiment():
    try:
        score, articles = news_brain.analyze_sentiment()
        return {
            "score": score,
            "status": "Bullish" if score > 0.1 else ("Bearish" if score < -0.1 else "Neutral"),
            "articles": articles[:5] # Top 5
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/trades")
async def get_trades():
    # Fix: Use absolute path to project root
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir) # Go up one level from stock_prediction
    log_path = os.path.join(project_root, "trade_log.csv")
    
    # Fallback to local if not found (development)
    if not os.path.exists(log_path):
        log_path = "trade_log.csv"
        
    if not os.path.exists(log_path):
        return {"trades": []}
        
    try:
        # Fix: Provide header names because CSV has none
        col_names = ["Timestamp", "Action", "Price", "Prediction", "Balance"]
        df = pd.read_csv(log_path, names=col_names)
        
        # Get Real-Time Price for P/L Calculation
        ticker = yf.Ticker("BTC-USD")
        current_price = ticker.fast_info['last_price']
        
        trades = []
        for _, row in df.iterrows():
            trade = row.to_dict()
            
            # Calculate Value of $100 Investment
            if "BUY" in str(trade['Action']).upper():
                buy_price = float(trade['Price'])
                # Formula: $100 * (Current / Original)
                current_val = 100 * (current_price / buy_price)
                trade['PnL'] = f"${current_val:.2f}"
                
                # Color Logic: Green if > $100, Red if < $100
                trade['PnL_Value'] = current_val 
            else:
                trade['PnL'] = "-"
                trade['PnL_Value'] = 0
                
            trades.append(trade)
                
            trades.append(trade)

        # return last 10 trades, reversed
        return {"trades": trades[::-1][:10], "current_price": current_price}
    except Exception as e:
        return {"error": str(e), "trades": []}

# Serve Frontend
current_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(current_dir, "static")
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
