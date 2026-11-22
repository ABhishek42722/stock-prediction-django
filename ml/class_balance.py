import pandas as pd
from config import TICKERS, CUT_DATE

THRESHOLDS = [3, 5, 7, 9]

last_day = pd.Timestamp(CUT_DATE) - pd.Timedelta(days=1)
prices = pd.read_csv("data/prices.csv", header=[0, 1], index_col=0, parse_dates=True,skiprows=[2])
close = prices["Close"][TICKERS]
close.loc[:"2020-04-23", "DKNG"] = float("nan")
next_day_return = ((close.shift(-1) / close - 1) * 100).loc["2018-01-01":last_day]

total = next_day_return.notna().sum().sum()
print(f"Total labelled rows: {total}\n")
for t in THRESHOLDS:
    positives = (next_day_return >= t).sum().sum()
    print(f"Rise of at least {t}%: {positives} rows ({positives / total:.2%})")

print("\nPositives at 3% per ticker:")
print((next_day_return >= 3).sum().sort_values(ascending=False))
print("\nPositives at 5% per ticker:")
print((next_day_return >= 5).sum().sort_values(ascending=False))
print("\nPositives at 7% per ticker:")
print((next_day_return >= 7).sum().sort_values(ascending=False))
print("\nPositives at 9% per ticker:")
print((next_day_return >= 9).sum().sort_values(ascending=False))