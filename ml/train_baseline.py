import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from sklearn.ensemble import RandomForestClassifier

train = pd.read_csv("data/train.csv", parse_dates=["date"])
valid = pd.read_csv("data/valid.csv", parse_dates=["date"])

flagged = train[train["earnings_flag"] == 1]
size_by_ticker = flagged.groupby("ticker")["label_return"].apply(lambda s: s.abs().mean())
fallback = size_by_ticker.mean()          # blank: one typical value for tickers with no training reports
for df in (train, valid):
    typical = df["ticker"].map(size_by_ticker).fillna(fallback)
    df["earn_size"] = typical * df["earnings_flag"]

THRESHOLD = 0.05

def train_baseline_model(features,rise,absolute=False):
    if absolute:
        if "earn_size" in features:
            print(f"Logistic Regression Results including earnings size for {rise}% move: ")
        else:
            print(f"Logistic Regression Results without including earnings size for {rise}% move: ")
    else:
        if "earn_size" in features:
            print(f"Logistic Regression Results including earnings size for {rise}% rise: ")
        else:
            print(f"Logistic Regression Results without including earnings size for {rise}% rise: ")
    # Train and valid tables
    if absolute:
        X_train, y_train = train[features], abs(train["label_return"]) >= rise
        X_valid, y_valid = valid[features], abs(valid["label_return"]) >= rise
    else:
        X_train, y_train = train[features], train["label_return"] >= rise
        X_valid, y_valid = valid[features], valid["label_return"] >= rise

    print("train shape, big-rise rate: ", X_train.shape, y_train.mean())
    print( X_valid.shape, y_valid.mean())

    # Train the first real model and look at what it predicts on validation.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_valid)[:, 1]
    pred = proba >= THRESHOLD

    print("sum of predictions: ", pred.sum())
    print("Precision score: ", precision_score(y_valid, pred, zero_division=0))
    print("Recall score: ", recall_score(y_valid, pred))
    print(f"Max Probability: {proba.max()}, Avg Probability: {proba.mean()}")

    # Train the same model with class_weight="balanced" and compare how well it ranks the validation days.
    model_w = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    model_w.fit(X_train, y_train)
    proba_w = model_w.predict_proba(X_valid)[:, 1]

    print("weighted min, mean, max:", proba_w.min(), proba_w.mean(), proba_w.max())
    print("baseline average precision:", average_precision_score(y_valid, proba))
    print("weighted average precision:", average_precision_score(y_valid, proba_w))
    print("baseline average precision per base rate: ",average_precision_score(y_valid, proba)/y_valid.mean())
    print("weighted average precision per base rate: ",average_precision_score(y_valid, proba_w)/y_valid.mean())
    

    for name, p in [("baseline", proba), ("weighted", proba_w)]:
        top = pd.Series(p).nlargest(64).index
        print(name, "real big rises among the top 64 days:", y_valid.loc[top].sum())


def train_RF_model(features,rise,absolute=False):
    if absolute:
        if "earn_size" in features:
            print(f"Random Forest Results including earnings size for {rise}% move: ")
        else:
            print(f"Random Forest Results without including earnings size for {rise}% move: ")
    else:
        if "earn_size" in features:
            print(f"Random Forest Results including earnings size for {rise}% rise: ")
        else:
            print(f"Random Forest Results without including earnings size for {rise}% rise: ")
    # Train and valid tables
    if absolute:
        X_train, y_train = train[features], abs(train["label_return"]) >= rise
        X_valid, y_valid = valid[features], abs(valid["label_return"]) >= rise
    else:
        X_train, y_train = train[features], train["label_return"] >= rise
        X_valid, y_valid = valid[features], valid["label_return"] >= rise

    print("train shape, big-rise rate: ", X_train.shape, y_train.mean())
    print( X_valid.shape, y_valid.mean())

    # Train the first real model and look at what it predicts on validation.
    model = RandomForestClassifier(n_estimators = 200, min_samples_leaf	= 20, random_state = 42, n_jobs = -1)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_valid)[:, 1]
    pred = proba >= THRESHOLD
    train_proba = model.predict_proba(X_train)[:, 1]

    print("sum of predictions: ", pred.sum())
    print("Precision score: ", precision_score(y_valid, pred, zero_division=0))
    print("Recall score: ", recall_score(y_valid, pred))
    print(f"Max Probability: {proba.max()}, Avg Probability: {proba.mean()}")
    print("training average precision: ",average_precision_score(y_train, train_proba))
    print("validation average precision:", average_precision_score(y_valid, proba))
    print("validation average precision per base rate: ",average_precision_score(y_valid, proba)/y_valid.mean())

    top = pd.Series(proba).nlargest(64).index
    print("random forest real big rises among the top 64 days:", y_valid.loc[top].sum())


FEATURES = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles" ] # 11 features
FEATURES_PRICE_ONLY = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20" ] # 7 features(only price features)
FEATURES_VOL_RATIO = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles", "volume_ratio" ] # 12 features 
FEATURES_EARN_FLAG = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles", "volume_ratio", "earnings_flag" ] # 13 features
FEATURES_EARN_SIZE = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles", "volume_ratio", "earnings_flag", "earn_size" ] # 14 features


train_baseline_model(FEATURES_EARN_FLAG,5,True)
train_baseline_model(FEATURES_EARN_SIZE,5,True)
train_baseline_model(FEATURES_EARN_FLAG,5)
train_baseline_model(FEATURES_EARN_SIZE,5)

train_RF_model(FEATURES_EARN_FLAG,5,True)
train_RF_model(FEATURES_EARN_SIZE,5,True)
train_RF_model(FEATURES_EARN_FLAG,5)
train_RF_model(FEATURES_EARN_SIZE,5)
