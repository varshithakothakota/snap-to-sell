import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import classify, price, safety, similar, ui, writer

RULES = yaml.safe_load((ROOT / "config/rules.yaml").read_text(encoding="utf-8"))
ITEMS = yaml.safe_load((ROOT / "config/categories.yaml").read_text(encoding="utf-8"))["items"]


@pytest.mark.parametrize("note", ["Nike shoes first copy", "REPLICA watch", "whatsapp me to buy", "old rifle"])
def test_risky_notes_warn(note):
    assert safety.check(note, {}, RULES)


@pytest.mark.parametrize("note", ["used 1 year, works fine", "glue gun, like new", "drum kit", "6 wine glasses"])
def test_normal_notes_do_not_warn(note):
    assert safety.check(note, {}, RULES) == []


def test_risky_item_type_warns():
    assert safety.check("unopened", ITEMS["Alcohol"], RULES)


def test_listing_only_uses_the_note():
    title, description, _ = writer.write("Headphones", ITEMS["Headphones"], "used 1 year, works fine")
    assert title == "Headphones - Used 1 year"
    assert description == "Headphones for sale.\n\nUsed 1 year, works fine."


def test_title_does_not_repeat_item_and_stays_short():
    assert writer.write("Headphones", {}, "Sony headphones, good")[0] == "Sony headphones"
    assert len(writer.write("Lamp", {}, "very " * 50)[0]) <= writer.MAX_TITLE


def test_missing_details_become_questions():
    questions = writer.write("T-shirt", ITEMS["T-shirt"], "blue")[2]
    assert "What size is it?" in questions and len(questions) == 4


def test_every_item_has_exactly_one_price_rule():
    for item in ITEMS.values():
        assert sum(key in item for key in ("mercari", "risky", "no_price")) == 1


def test_photo_is_prepared_for_clip():
    x = classify.prepare(Image.new("RGBA", (300, 100)))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32


@pytest.mark.skipif(not classify.is_ready(), reason="CLIP is not downloaded")
def test_clip_recognises_a_real_photo():
    from sklearn.datasets import load_sample_image

    photo = Image.fromarray(load_sample_image("flower.jpg"))
    labels = {name: {"photo": f"a {name}"} for name in ["temple", "flower", "laptop", "dog"]}
    name, confidence = classify.classify(classify.load(), photo, labels)[0]
    assert name == "flower" and confidence > 0.9


@pytest.fixture(scope="module")
def index():
    rows = [("Sony WH headphones", "Audio", 90), ("SONY wh headphones", "Audio", 80),
            ("Beats Studio", "Audio", 100), ("Portable speaker", "Audio", 20), ("Sony camera", "Cameras", 300)]
    return similar.build(pd.DataFrame(rows, columns=["name", "category_name", "price"]))


def test_similar_stays_in_category_and_skips_same_names(index):
    found = similar.find(index, "Audio", "Sony WH, used 1 year", "Headphones")
    assert found["Listing"].tolist() == ["Sony WH headphones"]
    assert found["Price"].tolist() == [90]


@pytest.mark.parametrize("note", ["used 1 year, works fine", "size 7 UK", "Marshall", "Marshall Kilburn II portable"])
def test_similar_finds_nothing_when_nothing_is_close(index, note):
    assert similar.find(index, "Audio", note).empty


def test_similar_prices_pull_the_estimate_part_of_the_way():
    assert price.blend(np.log1p(20), []) == np.log1p(20)
    assert 20 < np.expm1(price.blend(np.log1p(20), [70, 80, 500])) < 80


@pytest.mark.parametrize("note, photo_damaged, count", [
    ("brand new sony headphone used for 3 months", False, 1),
    ("brand new sony headphone used for 3 months", True, 2),
    ("used 1 year, works fine", True, 1),
    ("used 1 year, headband broken", True, 0),
    ("brand new, never used", False, 0),
    ("like new, used twice", False, 0),
    ("bought brand new, used 1 year", False, 0),
])
def test_dishonest_notes_warn(note, photo_damaged, count):
    assert len(safety.check_honesty(note, photo_damaged)) == count


def test_damage_words_in_note():
    assert safety.says_damaged("screen is cracked") and safety.says_damaged("for parts")
    assert not safety.says_damaged("not damaged, no scratches") and not safety.says_damaged("works fine")


@pytest.mark.parametrize("item, note, word", [
    ("Watch", "One sitter cusion sofa, soft and clean", "sofa"),
    ("Sofa", "One sitter cusion sofa, soft and clean", None),
    ("Watch", "brown strap, works fine", None),
    ("Mobile phone", "iphone 7 with case and headphones", None),
    ("Mobile phone", "red phone case", "phone case"),
    ("Sneakers", "Nike shoes, size 7", None),
    ("Lamp", "small table lamp", None),
    ("Ladder", "steel ladder, 6 feet", None),
])
def test_note_about_another_item(item, note, word):
    assert safety.other_item(note, item, ITEMS) == word


def test_note_settles_close_calls_only():
    ranked = [("Chair", 0.6), ("Sofa", 0.3), ("Lamp", 0.06), ("Watch", 0.04)]
    assert classify.choose(ranked, {"Sofa"}, 0.5) == ("Sofa", 0.3)
    assert classify.choose(ranked, {"Watch"}, 0.5) == ("Chair", 0.6)
    assert classify.choose(ranked, set(), 0.7) == (None, 0.6)


def test_item_name_is_not_a_product_word():
    assert similar.product_words("Sony headphone, used 1 year", "Headphones") == "sony"


def test_listing_names_cannot_add_html():
    html = ui.similar_list(pd.DataFrame({"Listing": ["<b>x</b>"], "Price": [5.0]}))
    assert "&lt;b&gt;x" in html
