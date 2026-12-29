import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import clean


def test_clean_drops_bad_rows_and_repeats():
    df = pd.DataFrame(
        [
            ["Shirt", "Men/Tops", "No description yet", 10],
            ["Free", "Men/Tops", "zero price", 0],
            ["Unknown", "Men/Tops", "missing price", None],
            ["Lamp", None, "no category", 5],
            ["Mug", "Home", "blue  mug", 7],
            ["Mug", "Home", "blue mug", 7],
        ],
        columns=["name", "category_name", "item_description", "price"],
    )
    seen, counts = set(), Counter()
    out = clean(df, seen, counts)
    assert out["name"].tolist() == ["Shirt", "Mug"]
    assert out["item_description"].tolist() == ["", "blue mug"]
    # A repeat in a later chunk is dropped too.
    assert clean(df, seen, counts).empty
