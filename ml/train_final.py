import pandas as pd
import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import datetime
from pathlib import Path
import numpy as np

Path("models").mkdir(exist_ok=True)

train = pd.read_csv("data/train.csv", parse_dates=["date"])
valid = pd.read_csv("data/valid.csv", parse_dates=["date"])
stack = pd.concat([train, valid], ignore_index=True)

flagged = stack[stack["earnings_flag"] == 1]
size_by_ticker = flagged.groupby("ticker")["label_return"].apply(lambda s: s.abs().mean())
fallback = size_by_ticker.mean()
stack["earn_size"] = stack["ticker"].map(size_by_ticker).fillna(fallback) * stack["earnings_flag"]
FEATURES_14 = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles", "volume_ratio","earnings_flag", "earn_size"]
X_train,y_train = stack[FEATURES_14],abs(stack["label_return"]) >= 5

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
pipe.fit(X_train, y_train)
first = stack["date"].min().date()
last = stack["date"].max().date()

artifact = {"pipeline": pipe, "features": FEATURES_14, "size_by_ticker": size_by_ticker.to_dict(), "fallback": float(fallback), "meta": {"model_name": "move5_logreg_v1", "target_description": "abs next-day return >= 5%", "train_dates": f"{first} to {last}", "row_len": len(stack), "sk_version": sklearn.__version__, "creation_time": datetime.datetime.now().isoformat(), "model_fit": "it was refit on train + validation after the final test"} }

joblib.dump(artifact, "models/move5_logreg_v1.joblib")

check = pd.concat([stack[stack["earnings_flag"] == 1].head(10), stack.head(10)])
preds_before = pipe.predict_proba(check[FEATURES_14])[:, 1]
np.save("models/check_preds.npy", preds_before)
check.to_csv("models/check_rows.csv", index=False)
print(preds_before)