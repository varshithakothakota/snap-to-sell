"""Snap to Sell. Run with: streamlit run app.py"""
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
load_price = st.cache_resource(lambda: joblib.load(price.MODEL))
load_similar = st.cache_resource(lambda: joblib.load(similar.INDEX))

st.set_page_config(page_title="Snap to Sell", page_icon="📷")
st.title("Snap to Sell")
st.write("Upload a photo, add a short note, and get a listing.")

categories, rules = read_config("categories.yaml"), read_config("rules.yaml")
items = categories["items"]

upload = st.file_uploader("Photo of your item", type=["jpg", "jpeg", "png", "webp"])
note = st.text_area("Short note", placeholder="Sony headphones, used 1 year, works fine", max_chars=500)

if not upload:
    st.stop()
try:
    image = Image.open(upload)
    image.load()
except (OSError, Image.DecompressionBombError):
    st.error("This photo could not be opened. Please try another one.")
    st.stop()
st.image(image, width=300)

guess = None
if classify.is_ready():
    name, confidence = classify.classify(load_clip(), image, items)[0]
    if confidence >= categories["min_confidence"]:
        guess = name
        st.write(f"Looks like: **{name}** ({confidence:.0%} confident)")
    else:
        st.info(f"Not sure about this photo. Best guess: {name} ({confidence:.0%}). Please pick the item type.")
else:
    st.info("The photo model is not downloaded yet, so please pick the item type.")

names = list(items)
item_name = st.selectbox("Item type", names, index=names.index(guess) if guess else None,
                         placeholder="Pick the item type", key=f"item-{upload.file_id}")
if not item_name:
    st.stop()
if not note.strip():
    st.info("Add a short note to get your listing.")
    st.stop()
item = items[item_name]

for warning in safety.check(note, item, rules):
    st.warning(f"{warning} This is advice, not a final decision.", icon="⚠️")

title, description, questions = writer.write(item_name, item, note)
st.subheader("Your listing")
title = st.text_input("Title", title)
description = st.text_area("Description", description, height=150)

listing = f"{title}\n\n{description}"
if "mercari" not in item:
    st.write("No price estimate for this type of item.")
elif not price.MODEL.exists():
    st.error("The price model is missing. Run: python src/price.py")
else:
    estimate = price.predict(load_price(), item["mercari"], note)
    for column, (label, value) in zip(st.columns(3), estimate.items()):
        column.metric(label.capitalize(), f"${value}")
    st.caption("Estimate (USD), based on old Mercari listings.")
    asking = st.number_input("Your price (USD)", min_value=1, value=estimate["typical"])
    listing += f"\n\nPrice: ${asking}"

    if similar.INDEX.exists():
        st.write("**Similar old listings**")
        matches = similar.find(load_similar(), item["mercari"], note, item_name)
        if matches.empty:
            st.caption("No close matches. Adding the brand and model to your note can help.")
        else:
            st.dataframe(matches, hide_index=True, alt="Similar old Mercari listings and their prices",
                         column_config={"Price": st.column_config.NumberColumn("Price (USD)", format="$%.0f")})
            st.caption("Matched by name only. Condition may differ, and prices are from 2017 or earlier. "
                       "If they differ from the estimate, a price in between is usually the safer pick.")

st.write("**Worth adding to your note:**")
for question in questions:
    st.write("- " + question)

st.write("**Copy your listing**")
st.code(listing, language=None, wrap_lines=True)
