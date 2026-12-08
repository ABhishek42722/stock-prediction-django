import pandas as pd

# Build a 5-day carry-forward sentiment column
data = pd.read_csv("data/model_data.csv", parse_dates=["date"])
data = data.sort_values(["ticker", "date"])

raw = data["sentiment"].mask(data["has_news"] == 0)

data["sentiment_carry"] = raw.groupby(data["ticker"]).ffill(limit=5).fillna(0)
data.to_csv("data/model_data_carry.csv", index=False)
