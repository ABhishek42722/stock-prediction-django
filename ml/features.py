import pandas as pd
import numpy as np
from config import TICKERS,DROPPED, CUT_DATE

raw = pd.read_csv("data/prices.csv", header=[0, 1], index_col=0, parse_dates=True)
close = raw["Close"].copy()
close.loc[:"2020-04-23", "DKNG"] = float("nan")
vol = raw["Volume"].copy()
vol.loc[:"2020-04-23", "DKNG"] = float("nan")

# earnings flag
earn = pd.read_csv("data/earnings_data.csv", parse_dates=["report_date"])
flags = {}
to_dict = {}
since_dict = {}
CAP = 10
for symbol in TICKERS:
    cal = close[symbol].dropna().index
    flag = pd.Series(False,index=cal)
    for day, h in zip(earn.loc[earn["ticker"] == symbol, "report_date"],
                      earn.loc[earn["ticker"] == symbol, "hour"]):
        i = cal.searchsorted(day)
        if i >= len(cal) or cal[i] != day:
            continue
        if h >= 16:
            flag.iloc[i] = True
        elif i > 0:
            flag.iloc[i-1] = True     
    flags[symbol] = flag

    # earnings proximity
    pos = np.flatnonzero(flag.values)            # positions of the flagged rows in this ticker's calendar
    idx = np.arange(len(cal))                    # position of every row
    nxt = np.searchsorted(pos, idx, side="left") # first flagged position at or after each row
    prv = np.searchsorted(pos, idx, side="right") - 1   # last flagged position at or before each row
    to_next = np.where(nxt < len(pos), pos[np.minimum(nxt, len(pos)-1)] - idx, CAP)
    since_last = np.where(prv >= 0, idx - pos[np.maximum(prv, 0)], CAP)
    to_dict[symbol]   = pd.Series(np.minimum(to_next,CAP), index=cal)     # blank 1: the capped to_next
    since_dict[symbol] = pd.Series(np.minimum(since_last,CAP), index=cal)    # blank 2: the capped since_last

def rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / loss)


ema12 = close.ewm(span=12, adjust=False).mean()
ema26 = close.ewm(span=26, adjust=False).mean()
macd = ema12 - ema26
macd_signal = macd.ewm(span=9, adjust=False).mean()

features = pd.DataFrame({
    "rsi": rsi(close).stack(),
    "macd": (macd / close).stack(),
    "macd_signal": (macd_signal / close).stack(),
    "dist_ma10": (close / close.rolling(10).mean() - 1).stack(),
    "dist_ma20": (close / close.rolling(20).mean() - 1).stack(),
    "dist_ma50": (close / close.rolling(50).mean() - 1).stack(),
    "volatility20": close.pct_change().rolling(20).std().stack(),
    "volume_ratio": (vol/vol.rolling(20).mean().shift(1)).stack(),
    "label_return": ((close.shift(-1) / close - 1) * 100).stack(),
    "earnings_flag": pd.DataFrame(flags).astype(float).stack(),
    "days_to_earn": pd.DataFrame(to_dict).astype(float).stack(),
    "days_since_earn": pd.DataFrame(since_dict).astype(float).stack(),
})
features = features.dropna()
features["earnings_flag"] = features["earnings_flag"].astype(int)
features.index.names = ["date", "ticker"]
features["days_to_earn"] = features["days_to_earn"].astype(int)
features["days_since_earn"] = features["days_since_earn"].astype(int)

print("before: ",features.shape)

cut_date = pd.Timestamp(CUT_DATE)
dates=features.index.get_level_values("date")
tickers=features.index.get_level_values("ticker")
features=features[(dates<cut_date)&~tickers.isin(DROPPED)]

# feature checks
print("after: ",features.shape)
print("dates:", features.index.get_level_values("date").min(),
      "to", features.index.get_level_values("date").max())
print("tickers:", features.index.get_level_values("ticker").nunique())
print(features.head())
features.to_csv("data/features.csv")

aapl = features.xs("AAPL", level="ticker")["volume_ratio"]   # use your real level name, or level=1
print(aapl.loc["2020-02-20":"2020-03-31"])
print(features["volume_ratio"].describe())
print(np.isinf(features["volume_ratio"]).sum())

flagged = features["earnings_flag"] == 1
print("flagged rows:", flagged.sum(), " share:", flagged.mean())

three = features.index.get_level_values("ticker").isin(["AAPL", "NFLX", "PG"])
print("AAPL+NFLX+PG flagged:", features.loc[three, "earnings_flag"].sum())

print(features.groupby(level="ticker")["earnings_flag"].sum())

print("earn proximity checks: ",features.shape)
print((features["days_to_earn"] == 0).sum(),(features["days_since_earn"] == 0).sum())
print(features["days_to_earn"].value_counts().sort_index())