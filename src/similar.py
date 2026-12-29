"""Find old listings like the seller's item. Build once with: python src/similar.py"""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "models" / "similar.joblib"
MIN_SCORE = 0.35  # 1 means the same words, 0 means no words in common

# Words about condition or use. They say nothing about which product it is.
FILLER = set("""used use new old works work working fine good great excellent perfect nice condition
like size worn never once twice bought brand scratch scratches damage damaged clean only still
year years month months week weeks day days sale selling read quality original""".split())
STOP_WORDS = FILLER | ENGLISH_STOP_WORDS


def product_words(note, item_name=""):
    """Keep only the words that describe the product."""
    text = re.sub(r"\b\d+\s*(years?|yrs?|months?|weeks?|days?)\b", " ", note.lower())
    text = re.sub(r"\bsize\s+\w+(\s+(uk|us|eu))?\b", " ", text)
    skip = STOP_WORDS | set(re.findall(r"\w+", item_name.lower()))
    return " ".join(w for w in re.findall(r"\w+", text) if w not in skip)


def build(df):
    """Turn listing names into TF-IDF vectors, so rare words like a model name count most."""
    df = df.sort_values("category_name", kind="stable").reset_index(drop=True)
    vectorizer = TfidfVectorizer(token_pattern=r"\w+", ngram_range=(1, 2), dtype=np.float32)
    vectors = vectorizer.fit_transform(df["name"].map(product_words))
    # Remember which rows belong to each category, so a search only looks there.
    rows = {c: (g.index[0], g.index[-1] + 1) for c, g in df.groupby("category_name")}
    return {"vectorizer": vectorizer, "vectors": vectors, "rows": rows,
            "names": df["name"].to_numpy(), "prices": df["price"].to_numpy()}


def find(index, category, note, item_name="", n=5):
    """Return up to n similar listings, closest first. Empty if nothing is close."""
    words = product_words(note, item_name)
    empty = pd.DataFrame({"Listing": [], "Price": []})
    if not words or category not in index["rows"]:
        return empty
    start, end = index["rows"][category]
    query = index["vectorizer"].transform([words])
    scores = (index["vectors"][start:end] @ query.T).toarray().ravel()
    # A word the data has never seen, such as a rare brand, makes every match less certain.
    known = [w in index["vectorizer"].vocabulary_ for w in words.split()]
    scores *= sum(known) / len(known)

    found, seen = [], set()
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < MIN_SCORE or len(found) == n:
            break
        name = index["names"][start + i]
        if name.lower() not in seen:  # skip listings with the same name
            seen.add(name.lower())
            found.append((name, float(index["prices"][start + i])))
    return pd.DataFrame(found, columns=["Listing", "Price"]) if found else empty


def main():
    config = yaml.safe_load((ROOT / "config" / "categories.yaml").read_text(encoding="utf-8"))
    wanted = {item["mercari"] for item in config["items"].values() if "mercari" in item}
    df = pd.read_csv(ROOT / "Data" / "clean.tsv", sep="\t", keep_default_na=False,
                     usecols=["name", "category_name", "price"])
    df = df[df["category_name"].isin(wanted)]
    INDEX.parent.mkdir(exist_ok=True)
    joblib.dump(build(df), INDEX, compress=3)
    print(f"Saved {len(df):,} listings from {len(wanted)} categories.")


if __name__ == "__main__":
    main()
