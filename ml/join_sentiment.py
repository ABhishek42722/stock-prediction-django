import pandas as pd

# Join the daily sentiment onto the features
features = pd.read_csv("data/features.csv", parse_dates=["date"])   
daily = pd.read_csv("data/daily_sentiment.csv", parse_dates=["trade_date"])
daily = daily.rename(columns={"Stock_symbol": "ticker", "trade_date": "date"})

data = features.merge(daily, on=["date", "ticker"], how='left')

# Fill the gaps, add the two flags, and save the table
first = daily.groupby("ticker")["date"].min()

data["n_articles"] = data["n_articles"].fillna(0)
data["has_news"] = (data["n_articles"] > 0).astype(int)
data["covered"] = (data["date"] >= data["ticker"].map(first)).astype(int)
data[["sentiment", "neutral"]] = data[["sentiment", "neutral"]].fillna(0)

print(data.shape)
print(data.isna().sum().sum())
print(pd.crosstab(data["covered"], data["has_news"]))

data.to_csv("data/model_data.csv", index=False)