"""Snap to Sell. Run with: streamlit run app.py"""
import io
from pathlib import Path

import joblib
import streamlit as st
import yaml
from PIL import Image

from src import classify, price, safety, similar, writer

CONFIG = Path(__file__).parent / "config"


def read_config(name):
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))


# Load each model once, not on every click.
load_clip = st.cache_resource(classify.load)


@st.cache_resource(max_entries=2)
def load_file(path, changed_at):
    """changed_at makes Streamlit load the file again after it is rebuilt."""
    return joblib.load(path)


def load_saved(path):
    return load_file(path, path.stat().st_mtime)


# Remember the answers for recent photos, so clicking around stays fast.
@st.cache_data(max_entries=20, show_spinner="Looking at the photo...")
def recognise(photo, items):
    return classify.classify(load_clip(), Image.open(io.BytesIO(photo)), items)


@st.cache_data(max_entries=20, show_spinner=False)
def damage_score(photo, item):
    return classify.damage_score(load_clip(), Image.open(io.BytesIO(photo)), item)


def photo_changed():
    """A note about the last photo should not end up on the next one."""
    if st.session_state.get("had_photo"):
        st.session_state.note = ""
    st.session_state.had_photo = st.session_state.photo is not None


OTHER = "Something else"

st.set_page_config(page_title="Snap to Sell", page_icon="📷")
st.title("Snap to Sell")
st.write("Upload a photo, add a short note, and get a listing.")

categories, rules = read_config("categories.yaml"), read_config("rules.yaml")
items = categories["items"]

upload = st.file_uploader("Photo of your item", type=["jpg", "jpeg", "png", "webp"],
                          key="photo", on_change=photo_changed)
note = st.text_area("Short note", placeholder="Sony headphones, used 1 year, works fine", max_chars=500, key="note")

if not upload:
    st.stop()
try:
    image = Image.open(upload)
    image.load()
    photo = upload.getvalue()
except (OSError, Image.DecompressionBombError):
    st.error("This photo could not be opened. Please try another one.")
    st.stop()
st.image(image, width=300)

guess = None
if classify.is_ready():
    ranked = recognise(photo, items)
    guess, confidence = classify.choose(ranked, safety.named_items(note, items), categories["min_confidence"])
    name = ranked[0][0]
    if guess and guess != name:
        st.write(f"Looks like: **{guess}** (from your photo and note)")
    elif guess:
        st.write(f"Looks like: **{guess}** ({confidence:.0%} confident)")
    else:
        st.info(f"Not sure about this photo. Best guess: {name} ({confidence:.0%}). Please pick the item type.")
else:
    st.info("The photo model is not downloaded yet, so please pick the item type.")

names = [*items, OTHER]
item_name = st.selectbox("Item type", names, index=names.index(guess) if guess else None,
                         placeholder="Pick the item type", key=f"item-{upload.file_id}-{guess}")
if not item_name:
    st.stop()
if item_name == OTHER:
    item_name = st.text_input("What is it?", placeholder="Ladder", max_chars=40).strip()
    if not item_name:
        st.stop()
    items = items | {item_name: {"photo": item_name, "no_price": True}}
if not note.strip():
    st.info("Add a short note to get your listing.")
    st.stop()
item = items[item_name]

other = safety.other_item(note, item_name, items)
if other:
    st.warning(f'The item type is "{item_name}", but your note is about "{other}". '
               "Please change the photo, the item type or the note.", icon="⚠️")
    if not st.checkbox("They are the same item, continue", key=f"same-{item_name}-{note}"):
        st.stop()

photo_damaged = (classify.is_ready()
                 and damage_score(photo, item) >= categories["damage_threshold"])
looks_damaged = photo_damaged or safety.says_damaged(note)
# The key changes with the guess, so a new photo or note sets the box again.
damaged = st.checkbox("The item is damaged or broken", value=looks_damaged,
                      key=f"damaged-{upload.file_id}-{item_name}-{looks_damaged}")

# If the seller unticks the box, trust them over the photo.
for warning in safety.check(note, item, rules) + safety.check_honesty(note, photo_damaged and damaged):
    st.warning(f"{warning} This is advice, not a final decision.", icon="⚠️")

title, description, questions = writer.write(item_name, item, note)
if damaged and not safety.says_damaged(note):
    questions.insert(0, "What is broken or damaged?")
st.subheader("Your listing")
title = st.text_input("Title", title)
description = st.text_area("Description", description, height=150)

listing = f"{title}\n\n{description}"
if "mercari" not in item:
    if "risky" in item:
        st.write("No price estimate for this type of item.")
    else:
        st.info("No price estimate: the old listings have too few items like this. "
                "Check what similar ones sell for near you.")
        asking = st.number_input("Your price (USD)", min_value=1, value=None, placeholder="Type your price")
        if asking:
            listing += f"\n\nPrice: ${asking}"
elif not price.MODEL.exists():
    st.error("The price model is missing. Run: python src/price.py")
else:
    price_note = safety.without_damage_words(note) if damaged else note
    matches, similar_range = [], None
    if similar.INDEX.exists():
        index = load_saved(similar.INDEX)
        matches, similar_range = similar.find(index, item["mercari"], price_note, item_name), index["range"]
    found = len(matches) > 0
    prices = matches["Price"] if found else []
    estimate = price.predict(load_saved(price.MODEL), item["mercari"], price_note, prices, similar_range, damaged)

    for column, (label, value) in zip(st.columns(3), estimate.items()):
        column.metric(label.capitalize(), f"${value}")
    st.caption("Estimate (USD), based on Mercari listings from 2017 or earlier"
               + (" and the similar listings below." if found else "."))
    if damaged:
        st.caption("Lowered because the item is damaged. Old listings in poor condition "
                   "sold for about 55% of the usual price.")
    asking = st.number_input("Your price (USD)", min_value=1, value=estimate["typical"])
    listing += f"\n\nPrice: ${asking}"

    st.write("**Similar old listings**")
    if found:
        st.dataframe(matches, hide_index=True, alt="Similar old Mercari listings and their prices",
                     column_config={"Price": st.column_config.NumberColumn("Price (USD)", format="$%.0f")})
        st.caption("Matched by name only, so the condition may differ.")
    else:
        st.caption("No close matches. Adding the brand and model to your note can help.")

st.write("**Worth adding to your note:**")
for question in questions:
    st.write("- " + question)

st.write("**Copy your listing**")
st.code(listing, language=None, wrap_lines=True)
