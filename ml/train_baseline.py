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

THRESHOLD = 0.05

def train_baseline_model(features,rise,absolute=False):
    if absolute:
        if "volume_ratio" in features:
            print(f"Logistic Regression Results with all features including vol ratio for {rise}% move: ")
        else:
            print(f"Logistic Regression Results with only price features for {rise}% move: ")
    else:
        if "volume_ratio" in features:
            print(f"Logistic Regression Results with all features including vol ratio for {rise}% rise: ")
        else:
            print(f"Logistic Regression Results with only price features for {rise}% rise: ")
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


def train_RF_model(features,rise):
    if "volume_ratio" in features:
        print(f"Random Forest Results with volume ratio feature for {rise}% rise: ")
    else:
        print(f"Random Forest Results without volume ratio feature for {rise}% rise: ")
    # Train and valid tables
    X_train, y_train = train[features], train["label_return"] >= rise
    X_valid, y_valid = valid[features], valid["label_return"] >= rise

    print("train shape, big-rise rate: ", X_train.shape, y_train.mean())
    print( X_valid.shape, y_valid.mean())

    # Train the first real model and look at what it predicts on validation.
    model = RandomForestClassifier(n_estimators = 200, min_samples_leaf	= 100, random_state = 42, n_jobs = -1)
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


FEATURES = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles" ]
FEATURES_PRICE_ONLY = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20" ]
FEATURES_VOL_RATIO = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles", "volume_ratio" ]


train_baseline_model(FEATURES_VOL_RATIO,5,True)
train_baseline_model(FEATURES_PRICE_ONLY,5,True)

