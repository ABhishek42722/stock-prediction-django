import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

train = pd.read_csv("data/train.csv", parse_dates=["date"])
test = pd.read_csv("data/test.csv", parse_dates=["date"])

# earn_size from TRAIN rows only (same block as before), applied to both
flagged = train[train["earnings_flag"] == 1]
size_by_ticker = flagged.groupby("ticker")["label_return"].apply(lambda s: s.abs().mean())
fallback = size_by_ticker.mean()
for df in (train, test):
    df["earn_size"] = df["ticker"].map(size_by_ticker).fillna(fallback) * df["earnings_flag"]

FEATURES_12 = ["rsi", "macd", "macd_signal", "dist_ma10", "dist_ma20", "dist_ma50", "volatility20", "sentiment", "has_news", "covered", "n_articles", "volume_ratio" ]   # your 12 inputs without earnings_flag and earn_size
FEATURES_14 = FEATURES_12 + ["earnings_flag", "earn_size"]
K = round(64 / 8738 * len(test))

def evaluate(name, model, features, rise, absolute):
    if absolute:
        y_train, y_test = abs(train["label_return"]) >= rise, abs(test["label_return"]) >= rise
    else:
        y_train, y_test = train["label_return"] >= rise, test["label_return"] >= rise
    model.fit(train[features], y_train)
    proba = model.predict_proba(test[features])[:, 1]
    ap = average_precision_score(y_test, proba)
    lift = ap/y_test.mean()                                 # blank 1: AP divided by the test base rate
    top = pd.Series(proba).nlargest(K).index
    print(f"{name} | {'move' if absolute else 'rise'} {rise}% | base rate {y_test.mean():.4f} | "
          f"AP {ap:.4f} | lift {lift:.2f} | top {K}: {y_test.loc[top].sum()}")

def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
def forest():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=42, n_jobs=-1)

for absolute in (True, False):
    evaluate("logistic balanced, 14 inputs", logistic(), FEATURES_14, 5, absolute)
    evaluate("forest leaf 20, 14 inputs", forest(), FEATURES_14, 5, absolute)
    evaluate("logistic balanced, 12 inputs (no earnings)", logistic(), FEATURES_12, 5, absolute)   # blank 2: same threshold as the others