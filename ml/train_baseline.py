import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

train = pd.read_csv("data/train.csv", parse_dates=["date"])
valid = pd.read_csv("data/valid.csv", parse_dates=["date"])

THRESHOLD = 0.05

FEATURES = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "neutral", "has_news", "covered", "n_articles" ]

# Train and valid tables
X_train, y_train = train[FEATURES], train["is_big_rise"]
X_valid, y_valid = valid[FEATURES], valid["is_big_rise"]

print("train shape, big-rise rate: ", X_train.shape, y_train.mean())
print( X_valid.shape, y_valid.mean())

# Always no check
pred = np.zeros(len(y_valid), dtype=bool)
print("always-no accuracy: ", accuracy_score(y_valid, pred))
print(precision_score(y_valid, pred, zero_division=0))
print(recall_score(y_valid, pred))

# Train the first real model and look at what it predicts on validation.
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)

proba = model.predict_proba(X_valid)[:, 1]
pred = proba >= THRESHOLD

print(pred.sum())
print(precision_score(y_valid, pred, zero_division=0))
print(recall_score(y_valid, pred))
print(proba.max(), proba.mean())
