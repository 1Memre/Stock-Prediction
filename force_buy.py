import ccxt
import time
import os
from datetime import datetime
from dotenv import load_dotenv

# Load Setup
load_dotenv()

API_KEY = os.getenv('BINANCE_API_KEY')
API_SECRET = os.getenv('BINANCE_API_SECRET')
SYMBOL = 'BTC/USDT'

print("--- FORCING BUY ORDER ---")

# Connect
exchange = ccxt.binance({
    'apiKey': API_KEY,
    'secret': API_SECRET,
    'enableRateLimit': True,
    'options': {'defaultType': 'spot'}
})
exchange.set_sandbox_mode(True)

try:
    # 1. Fetch Price
    ticker = exchange.fetch_ticker(SYMBOL)
    price = ticker['last']
    print(f"Current Price: ${price}")

    # 2. Calculate Amount ($100 USD worth)
    amount_usdt = 100.0
    amount_btc = amount_usdt / price
    
    # 3. Execute
    print(f"Buying {amount_btc:.6f} BTC...")
    order = exchange.create_market_buy_order(SYMBOL, amount_btc)
    
    print(" [SUCCESS] SUCCESS!")
    print(f"Order ID: {order['id']}")
    
    # 4. Log to CSV (for Dashboard)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Fetch new balance for log
    bal = exchange.fetch_balance()
    usdt_free = bal['USDT']['free']
    
    log_entry = f"{timestamp},BUY (FORCE),{price},MANUAL,{usdt_free}\n"
    with open("trade_log.csv", "a") as f:
        f.write(log_entry)
    print("Logged to Dashboard.")

except Exception as e:
    print(f" [ERROR] ERROR: {e}")
