import pandas as pd
from config import CUT_DATE

# Merge news rows to headline score rows
news = pd.read_csv("data/news_filtered.csv", parse_dates=["Date"])
scores = pd.read_csv("data/headline_scores.csv")
news = news.merge(scores, left_on="Article_title", right_on="title", how="left")

last_day = pd.Timestamp(CUT_DATE) - pd.Timedelta(days=1)
prices = pd.read_csv("data/prices.csv", header=[0, 1], index_col=0, parse_dates=True, skiprows=[2])
prices = prices.loc["2018-01-01":last_day]

# Merge news rows to nearest(<) price rows(trading days)
days = pd.DataFrame({"trade_date": prices.index})
days=days.sort_values("trade_date")
news["Date"]=news["Date"].dt.tz_localize(None)
news = news.sort_values("Date")
news = pd.merge_asof(news, days, left_on="Date", right_on="trade_date",
                  direction="forward", allow_exact_matches=False)
news = news.dropna(subset=["trade_date"])

# Average the scores per ticker and trading day, and save the daily table.
news["sentiment"] = news["positive"] - news["negative"]

daily = news.groupby(["Stock_symbol", "trade_date"]).agg(
    sentiment=("sentiment", "mean"),
    neutral=("neutral", "mean"),
    n_articles=("sentiment", "size"),
).reset_index()

daily.to_csv("data/daily_sentiment.csv", index=False)

first = daily.groupby("Stock_symbol")["trade_date"].min().sort_values()
print(first)