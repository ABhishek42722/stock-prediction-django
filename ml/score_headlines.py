import os
import pandas as pd
from transformers import pipeline

LIMIT = None
CHUNK= 2000
OUT = "data/headline_scores.csv"

clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True)

# distinct headlines
n = pd.read_csv("data/news_filtered.csv")
titles = n["Article_title"].dropna().drop_duplicates().tolist()
titles = titles[:LIMIT]

# skip headlines that are already scored (this is what makes a restart safe)
if os.path.exists(OUT):
    done = set(pd.read_csv(OUT)["title"])
else:
    done = set()
titles = [t for t in titles if t not in done]

# score in chunks and append each chunk to the file
for start in range(0, len(titles), CHUNK):
    chunk = titles[start:start + CHUNK]
    results = clf(chunk, batch_size=32)

    rows = []
    for title, result in zip(chunk, results):
        scores = {r["label"]: r["score"] for r in result}
        rows.append({"title": title,
                     "positive": scores["positive"],
                     "neutral": scores["neutral"], 
                     "negative": scores["negative"]})

    pd.DataFrame(rows).to_csv(OUT, mode="a", index=False, header= False if os.path.exists(OUT) else True)
    print("finished", start + len(chunk), "of", len(titles))
