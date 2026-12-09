import pandas as pd
from config import TRAIN_END, VALID_END

data = pd.read_csv("data/model_data_carry.csv", parse_dates=["date"])
data["is_big_rise"] = data["label_return"] >= 9

train = data[data["date"] <= TRAIN_END]
valid = data[(data["date"] > TRAIN_END) & (data["date"] <= VALID_END)]
test  = data[data["date"] > VALID_END]

for name, part in [("train", train), ("valid", valid), ("test", test)]:
    print(name, len(part), part["is_big_rise"].sum(), part["date"].min(), part["date"].max())

train.to_csv("data/train.csv", index=False)
valid.to_csv("data/valid.csv", index=False)
test.to_csv("data/test.csv", index=False)