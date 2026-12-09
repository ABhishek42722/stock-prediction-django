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

def train_model(features):
    if "sentiment" in features:
        print("Results with news features: ")
    else:
        print("Results with only price features: ")
    # Train and valid tables
    X_train, y_train = train[features], train["is_big_rise"]
    X_valid, y_valid = valid[features], valid["is_big_rise"]

    print("train shape, big-rise rate: ", X_train.shape, y_train.mean())
    print( X_valid.shape, y_valid.mean())

    # Train the first real model and look at what it predicts on validation.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_valid)[:, 1]
    pred = proba >= THRESHOLD

    print(pred.sum())
    print(precision_score(y_valid, pred, zero_division=0))
    print(recall_score(y_valid, pred))
    print(proba.max(), proba.mean())

    # Train the same model with class_weight="balanced" and compare how well it ranks the validation days.
    model_w = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    model_w.fit(X_train, y_train)
    proba_w = model_w.predict_proba(X_valid)[:, 1]

    print("weighted min, mean, max:", proba_w.min(), proba_w.mean(), proba_w.max())
    print("baseline average precision:", average_precision_score(y_valid, proba))
    print("weighted average precision:", average_precision_score(y_valid, proba_w))

    for name, p in [("baseline", proba), ("weighted", proba_w)]:
        top = pd.Series(p).nlargest(64).index
        print(name, "real big rises among the top 64 days:", y_valid.loc[top].sum())

FEATURES = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles" ]
FEATURES_ONLY_PRICE = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20" ]

train_model(FEATURES)
train_model(FEATURES_ONLY_PRICE)
