from config import TICKERS 
import yfinance as yf
import pandas as pd

frames = []
for symbol in TICKERS:
    try:
        d = yf.Ticker(symbol).get_earnings_dates(limit=100)
    except Exception as e:
        print("failed:",symbol,e)
        continue
    if d is None or d.empty:
        print("no data:",symbol)
        continue
    t = pd.DataFrame({
        "ticker": symbol,
        "report_date": d.index.normalize().tz_localize(None),
        "hour": d.index.hour,
    })
    frames.append(t)
earnings = pd.concat(frames,ignore_index=True)
earnings.to_csv("data/earnings_data.csv",index=False)

recent = earnings[(earnings["report_date"] >= "2018-01-01") & (earnings["report_date"] <= "2023-12-31")]
print(earnings["hour"].value_counts().sort_index())