"""Find old listings like the seller's item. Build once with: python -m src.similar"""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from src import price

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
    own = set(re.findall(r"\w+", item_name.lower()))
    skip = STOP_WORDS | own | {w.removesuffix("s") for w in own} | {w + "s" for w in own}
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
    close = np.flatnonzero(scores >= MIN_SCORE)
    for i in close[np.argsort(-scores[close], kind="stable")]:
        if len(found) == n:
            break
        name = index["names"][start + i]
        if name.lower() not in seen:  # skip listings with the same name
            seen.add(name.lower())
            found.append((name, float(index["prices"][start + i])))
    return pd.DataFrame(found, columns=["Listing", "Price"]) if found else empty


def score(index, saved, df, style):
    """Real, model-only and blended log prices for listings that have matches."""
    text = price.make_text(df, style)
    log_prices = saved["model"].predict(price.features(df["category_name"], text))
    result = []
    for own, category, real, note, log_price in zip(
            df["name"], df["category_name"], df["price"], text, log_prices):
        # The listing itself is in the index, so leave out anything with its own name.
        near = [p for name, p in find(index, category, note, n=6).to_numpy()
                if name.lower() != own.lower()][:5]
        if near:
            result.append((np.log1p(real), log_price, price.blend(log_price, near)))
    return np.array(result, dtype=float)


def measure_range(index, df):
    """Set the price range from validation listings, then report scores on test listings."""
    saved = joblib.load(price.MODEL)
    df = price.take_sample(df)  # same rows and order as in training
    a, b = int(price.SAMPLE * 0.8), int(price.SAMPLE * 0.9)
    val, test = (d[d["category_name"].isin(index["rows"])].sample(3000, random_state=price.SEED)
                 for d in (df[a:b], df[b:]))
    styles = price.STYLES[1:]  # the two short-note styles

    v = np.concatenate([score(index, saved, val, s) for s in styles])
    low, high = np.quantile(v[:, 0] - v[:, 2], [price.LOW, price.HIGH])
    index["range"] = (float(low), float(high))
    print(f"range multipliers: x{np.exp(low):.2f} to x{np.exp(high):.2f}")

    for s in styles:
        t = score(index, saved, test, s)
        error = t[:, 0] - t[:, 2]
        print(f"TEST ({s}), {len(t)} of {len(test)} with matches: "
              f"model {price.rmsle(t[:, 0], t[:, 1]):.3f}, blended {price.rmsle(t[:, 0], t[:, 2]):.3f}, "
              f"real price inside range {np.mean((error >= low) & (error <= high)):.1%}")


def main():
    config = yaml.safe_load((ROOT / "config" / "categories.yaml").read_text(encoding="utf-8"))
    wanted = {item["mercari"] for item in config["items"].values() if "mercari" in item}
    df = price.load_clean()
    listings = df.loc[df["category_name"].isin(wanted), ["name", "category_name", "price"]]
    INDEX.parent.mkdir(exist_ok=True)
    index = build(listings)
    measure_range(index, df)
    joblib.dump(index, INDEX, compress=3)
    print(f"Saved {len(listings):,} listings from {len(wanted)} categories.")


if __name__ == "__main__":
    main()
