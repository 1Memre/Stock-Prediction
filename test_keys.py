import ccxt
import os
from dotenv import load_dotenv

load_dotenv()

KEY = os.getenv('BINANCE_API_KEY')
SECRET = os.getenv('BINANCE_API_SECRET')

print(f"Testing Key: {KEY[:5]}...")

# 1. Test Futures
print("\n--- Testing FUTURES Testnet ---")
try:
    ex_future = ccxt.binance({
        'apiKey': KEY, 'secret': SECRET,
        'options': {'defaultType': 'future'}
    })
    # Use update to avoid wiping other endpoints
    ex_future.urls['api'].update({
        'fapiPublic': 'https://testnet.binancefuture.com/fapi/v1',
        'fapiPrivate': 'https://testnet.binancefuture.com/fapi/v1',
    })
    bal = ex_future.fetch_balance()
    print(" [SUCCESS] SUCCESS on FUTURES!")
except Exception as e:
    print(f" [ERROR] FAILED on FUTURES: {e}")

# 2. Test Spot
print("\n--- Testing SPOT Testnet ---")
try:
    ex_spot = ccxt.binance({
        'apiKey': KEY, 'secret': SECRET,
        'options': {'defaultType': 'spot'}
    })
    ex_spot.set_sandbox_mode(True) # Native support for Spot
    bal = ex_spot.fetch_balance()
    print(" [SUCCESS] SUCCESS on SPOT Testnet!")
except Exception as e:
    print(f" [ERROR] FAILED on SPOT Testnet: {e}")

# 3. Test REAL MAINNET (Safety Check)
print("\n--- Testing REAL MAINNET (Read-Only) ---")
try:
    ex_real = ccxt.binance({
        'apiKey': KEY, 'secret': SECRET,
        # No URL override = Default Mainnet
    })
    bal = ex_real.fetch_balance()
    print(" [SUCCESS] SUCCESS on REAL MAINNET! (Beware: These are Real Money Keys)")
except Exception as e:
    print(f" [ERROR] FAILED on REAL MAINNET: {e}")
