"""Clean the Mercari data. Run: python src/data.py"""
from collections import Counter
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "Data"
# Brand, condition and shipping are left out because the app does not have them.
COLUMNS = ["name", "category_name", "item_description", "price"]


def clean(df, seen, counts):
    """Clean one chunk. `seen` remembers rows from earlier chunks, to find repeats."""
    df = df[COLUMNS].copy()
    counts["rows read"] += len(df)

    price = pd.to_numeric(df["price"], errors="coerce")
    bad_price = ~(price > 0)  # true for zero, negative and missing prices
    counts["dropped: zero or missing price"] += int(bad_price.sum())
    df = df[~bad_price]

    # Tidy spaces, and treat the dataset's placeholder text as empty.
    for col in ["name", "category_name", "item_description"]:
        df[col] = df[col].fillna("").str.split().str.join(" ")
    placeholder = df["item_description"].str.lower() == "no description yet"
    counts["placeholder descriptions emptied"] += int(placeholder.sum())
    df.loc[placeholder, "item_description"] = ""

    no_category = df["category_name"] == ""
    counts["dropped: no category"] += int(no_category.sum())
    df = df[~no_category]

    # Identical listings could land in both train and test and flatter the score.
    keep = []
    for key in pd.util.hash_pandas_object(df, index=False):
        keep.append(key not in seen)
        seen.add(key)
    counts["dropped: exact repeat"] += len(keep) - sum(keep)
    df = df[keep]

    counts["rows kept"] += len(df)
    return df


def main():
    seen, counts = set(), Counter()
    chunks = pd.read_csv(DATA / "train.tsv", sep="\t", usecols=COLUMNS,
                         keep_default_na=False, chunksize=100_000)
    # Work in chunks so the whole file is never in memory at once.
    for i, chunk in enumerate(chunks):
        clean(chunk, seen, counts).to_csv(
            DATA / "clean.tsv", sep="\t", index=False, encoding="utf-8",
            mode="w" if i == 0 else "a", header=i == 0)
    for label, n in counts.items():
        print(f"{label}: {n:,}")


if __name__ == "__main__":
    main()
