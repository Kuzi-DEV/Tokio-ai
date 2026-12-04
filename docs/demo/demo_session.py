"""Reproduces the output replayed in demo.svg:  python docs/demo/demo_session.py"""
import tokio_ai as t
spy = t.load_prices("SPY")
lab = t.Lab(spy, vs="market")

def peek(d, n):
    # buy when tomorrow's close is higher (a hidden lookahead)
    return (d.close.shift(-1) > d.close.rolling(n).mean()).astype(float)

try:
    lab.run(peek, n=20)
except Exception as e:
    print("ERR", type(e).__name__, e)

def sma_cross(d, fast, slow):
    return (d.close.rolling(fast).mean() > d.close.rolling(slow).mean()).astype(float)

for f in (10, 20, 50):
    for s in (100, 150, 200):
        lab.run(sma_cross, fast=f, slow=s)
print("CHECK")
print(lab.check())
