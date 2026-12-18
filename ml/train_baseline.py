import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from collections import Counter

train = pd.read_csv("data/train.csv", parse_dates=["date"])
valid = pd.read_csv("data/valid.csv", parse_dates=["date"])

flagged = train[train["earnings_flag"] == 1]
size_by_ticker = flagged.groupby("ticker")["label_return"].apply(lambda s: s.abs().mean())
fallback = size_by_ticker.mean()          # blank: one typical value for tickers with no training reports
for df in (train, valid):
    typical = df["ticker"].map(size_by_ticker).fillna(fallback)
    df["earn_size"] = typical * df["earnings_flag"]

THRESHOLD = 0.05

def train_model(features,rise,absolute=False,mod="logistic"):
    if absolute:
        if "days_to_earn" in features:
            print(f"{mod} Results including earnings proximity for {rise}% move: ")
        else:
            print(f"{mod} Results without including earnings proximity for {rise}% move: ")
        X_train, y_train = train[features], abs(train["label_return"]) >= rise # Train and valid tables
        X_valid, y_valid = valid[features], abs(valid["label_return"]) >= rise
    else:
        if "days_to_earn" in features:
            print(f"{mod} Results including earnings proximity for {rise}% rise: ")
        else:
            print(f"{mod} Results without including earnings proximity for {rise}% rise: ")
        X_train, y_train = train[features], train["label_return"] >= rise
        X_valid, y_valid = valid[features], valid["label_return"] >= rise 

    print("train shape, big-rise rate: ", X_train.shape, y_train.mean())
    print( X_valid.shape, y_valid.mean())

    # Train the first real model and look at what it predicts on validation.
    if mod=="logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    elif mod=="rf":
        model = RandomForestClassifier(n_estimators = 200, min_samples_leaf	= 20, random_state = 42, n_jobs = -1)

    else: raise ValueError("mod must be 'logistic' or 'rf'")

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
    print("plain real big rises among the top 64 days:", y_valid.loc[top].sum())

    if mod=="logistic":
        # Train the same model with class_weight="balanced" and compare how well it ranks the validation days.
        model_w = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        model_w.fit(X_train, y_train)
        proba_w = model_w.predict_proba(X_valid)[:, 1]

        print("weighted min, mean, max:", proba_w.min(), proba_w.mean(), proba_w.max())
        print("baseline average precision:", average_precision_score(y_valid, proba))
        print("weighted average precision:", average_precision_score(y_valid, proba_w))
        print("baseline average precision per base rate: ",average_precision_score(y_valid, proba)/y_valid.mean())
        print("weighted average precision per base rate: ",average_precision_score(y_valid, proba_w)/y_valid.mean())

        top_w = pd.Series(proba_w).nlargest(64).index
        print("weighted real big rises among the top 64 days:", y_valid.loc[top_w].sum())


def train_model_smote(features,rise,absolute=False,mod="logistic"):
    if absolute:
        if "days_to_earn" in features:
            print(f"{mod} Results including earnings proximity for {rise}% move with smote: ")
        else:
            print(f"{mod} Results without including earnings proximity for {rise}% move with smote: ")
        X_train, y_train = train[features], abs(train["label_return"]) >= rise # Train and valid tables
        X_valid, y_valid = valid[features], abs(valid["label_return"]) >= rise
    else:
        if "days_to_earn" in features:
            print(f"{mod} Results including earnings proximity for {rise}% rise with smote: ")
        else:
            print(f"{mod} Results without including earnings proximity for {rise}% rise with smote: ")
        X_train, y_train = train[features], train["label_return"] >= rise
        X_valid, y_valid = valid[features], valid["label_return"] >= rise 

    print("train shape, big-rise rate: ", X_train.shape, y_train.mean())
    print( X_valid.shape, y_valid.mean())

    BINARY = ["has_news", "covered", "earnings_flag"]
    CONT = [c for c in features if c not in BINARY]

    prep = ColumnTransformer([("scale", StandardScaler(), CONT)], remainder="passthrough")
    cat_idx = list(range(len(CONT), len(features)))  

    # Train the first real model and look at what it predicts on validation.
    if mod=="logistic":
        model = Pipeline([
            ("prep", prep),
            ("smote", SMOTENC(categorical_features=cat_idx, random_state=42)),
            ("clf", LogisticRegression(max_iter=1000)),      # blank 1: same value as your existing model
        ])

    elif mod=="rf":
         model = Pipeline([
            ("prep", prep),
            ("smote", SMOTENC(categorical_features=cat_idx, random_state=42)),
            ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=42, n_jobs=-1)),      # blank 1: same value as your existing model
        ])

    else: raise ValueError("mod must be 'logistic' or 'rf'")

    _, y_res = SMOTENC(categorical_features=cat_idx, random_state=42).fit_resample(prep.fit_transform(X_train), y_train)
    print("class counts before:", Counter(y_train), "after:", Counter(y_res))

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
    print("plain smote real big rises among the top 64 days:", y_valid.loc[top].sum())

    if mod=="logistic":
        # Train the same model with class_weight="balanced" and compare how well it ranks the validation days.
        model_w = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        model_w.fit(X_train, y_train)
        proba_w = model_w.predict_proba(X_valid)[:, 1]

        print("weighted min, mean, max:", proba_w.min(), proba_w.mean(), proba_w.max())
        print("smote average precision:", average_precision_score(y_valid, proba))
        print("weighted average precision:", average_precision_score(y_valid, proba_w))
        print("smote average precision per base rate: ",average_precision_score(y_valid, proba)/y_valid.mean())
        print("weighted average precision per base rate: ",average_precision_score(y_valid, proba_w)/y_valid.mean())

        top_w = pd.Series(proba_w).nlargest(64).index
        print("weighted smote real big rises among the top 64 days:", y_valid.loc[top_w].sum())

FEATURES_OG = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles" ] # 11 features
FEATURES_PRICE_ONLY = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20" ] # 7 features(only price features)
FEATURES_NEW = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles", "volume_ratio", "earnings_flag", "earn_size", "days_to_earn", "days_since_earn" ] # 16 features
FEATURES_14 = [f for f in FEATURES_NEW if f not in ("days_to_earn", "days_since_earn")]

# 1. regression test (14 inputs): compare with Task 23
train_model(FEATURES_14, 5, True)             # logistic move: plain 0.2352, weighted 0.2394
train_model(FEATURES_14, 5, False)            # logistic rise: plain 0.1248, weighted 0.1258
train_model(FEATURES_14, 5, True, "rf")       # forest move: 0.2351, top-64 hits 31
train_model(FEATURES_14, 5, False, "rf")      # forest rise: 0.1146, hits 14