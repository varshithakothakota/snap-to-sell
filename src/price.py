"""Price model: TF-IDF + Ridge on log price. Train with: python src/price.py"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "price.joblib"
SEED = 42
SAMPLE = 400_000  # rows used, so training fits in this laptop's memory
SIMILAR_SHARE = 0.3  # weight of similar listings, chosen on validation data
# Items rated "poor" (1,439 listings) compared with our estimate: middle 80% and the median.
DAMAGED = {"low": 0.25, "typical": 0.55, "high": 1.37}
LOW, HIGH = 0.10, 0.90  # the range should hold about 80% of real prices


def first_words(text, n=5):
    return text.str.split().str[:n].str.join(" ")


def make_text(df, style):
    """full = name + description. The other two imitate a seller's short note."""
    if style == "full":
        return df["name"] + " " + df["item_description"]
    if style == "name only":
        return df["name"]
    return first_words(df["item_description"])  # "first 5 words"


STYLES = ["full", "name only", "first 5 words"]


def features(category, text):
    return pd.DataFrame({"category": category, "text": text})


def build():
    return make_pipeline(
        ColumnTransformer([
            # The full category and each of its parts become yes/no features.
            ("category", CountVectorizer(binary=True, token_pattern=r"[^/]+"), "category"),
            ("full_category", CountVectorizer(binary=True, token_pattern=r".+"), "category"),
            ("text", TfidfVectorizer(min_df=5, sublinear_tf=True, dtype=np.float32), "text"),
        ]),
        Ridge(alpha=2.0, solver="lsqr"),
    )


def rmsle(log_true, log_pred):
    return float(np.sqrt(np.mean((log_true - log_pred) ** 2)))


def load_clean():
    return pd.read_csv(ROOT / "Data" / "clean.tsv", sep="\t", keep_default_na=False)


def take_sample(df):
    """The same rows in the same order every time, because the seed is fixed."""
    return df.sample(SAMPLE, random_state=SEED).reset_index(drop=True)


def train():
    # The sample is already shuffled by a fixed seed: 80% / 10% / 10%.
    df = take_sample(load_clean())
    a, b = int(SAMPLE * 0.8), int(SAMPLE * 0.9)
    tr, va, te = df[:a], df[a:b], df[b:]
    y = {k: np.log1p(d["price"].to_numpy()) for k, d in [("tr", tr), ("va", va), ("te", te)]}

    # Baseline: the median price of the category, from training rows only.
    medians = np.log1p(tr.groupby("category_name")["price"].median())
    overall = np.log1p(tr["price"].median())

    def baseline(d):
        return d["category_name"].map(medians).fillna(overall).to_numpy()

    # Two ways to train: on full listings, or on a mix of full and short text.
    pick = np.random.default_rng(SEED).integers(0, 3, len(tr))
    mixed = np.select([pick == i for i in range(3)], [make_text(tr, s) for s in STYLES])
    models = {}
    for name, text in [("full text", make_text(tr, "full")), ("mixed text", mixed)]:
        models[name] = build().fit(features(tr["category_name"], text), y["tr"])

    def score(model, d, truth):
        return {s: rmsle(truth, model.predict(features(d["category_name"], make_text(d, s))))
                for s in STYLES}

    print("VALIDATION RMSLE (lower is better), baseline", round(rmsle(y["va"], baseline(va)), 4))
    val = {name: score(m, va, y["va"]) for name, m in models.items()}
    for name, s in val.items():
        print(f"  trained on {name}:", {k: round(v, 4) for k, v in s.items()})
    # The app gets short notes, so choose the model that is best on short text.
    best = min(val, key=lambda n: val[n]["name only"] + val[n]["first 5 words"])
    model = models[best]

    # Range: how far off were we on short validation text? Keep the middle 80%.
    errors = np.concatenate([
        y["va"] - model.predict(features(va["category_name"], make_text(va, s))) for s in STYLES[1:]])
    low, high = np.quantile(errors, [LOW, HIGH])

    print("chosen: trained on", best)
    print("TEST RMSLE, baseline", round(rmsle(y["te"], baseline(te)), 4))
    print("  model:", {k: round(v, 4) for k, v in score(model, te, y["te"]).items()})
    for s in STYLES[1:]:
        err = y["te"] - model.predict(features(te["category_name"], make_text(te, s)))
        print(f"  real price inside range ({s}): {np.mean((err >= low) & (err <= high)):.1%}")
    print(f"range multipliers: x{np.exp(low):.2f} to x{np.exp(high):.2f}")

    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "low": low, "high": high}, MODEL, compress=3)


def blend(log_price, similar_prices):
    """Move the model's log price part of the way to the middle similar price."""
    if len(similar_prices) == 0:
        return log_price
    return (1 - SIMILAR_SHARE) * log_price + SIMILAR_SHARE * np.log1p(np.median(similar_prices))


def predict(saved, category, note, similar_prices=(), similar_range=None, damaged=False):
    """Return low, typical and high price in US dollars.

    similar_range is the (low, high) error range measured with similar listings included.
    """
    log_price = saved["model"].predict(features([category], [note]))[0]
    low, high = saved["low"], saved["high"]
    if len(similar_prices):
        log_price = blend(log_price, similar_prices)
        low, high = similar_range
    shifts = {"low": low, "typical": 0, "high": high}
    if damaged:
        shifts = {k: np.log(times) for k, times in DAMAGED.items()}
    # 3 dollars is the lowest price in the training data.
    return {k: max(3, round(float(np.expm1(log_price + shift)))) for k, shift in shifts.items()}


if __name__ == "__main__":
    train()
