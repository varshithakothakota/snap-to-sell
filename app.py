"""Snap to Sell. Run with: streamlit run app.py"""
import io
from pathlib import Path

import joblib
import streamlit as st
import yaml
from PIL import Image, ImageOps

from src import classify, price, safety, similar, ui, writer

CONFIG = Path(__file__).parent / "config"


def read_config(name):
    return yaml.safe_load((CONFIG / name).read_text(encoding="utf-8"))


# Load each model once, not on every click.
load_clip = st.cache_resource(classify.load, show_spinner="Getting ready. The first visit can take a minute...")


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


def show_sample():
    with st.container(horizontal_alignment="center"):
        st.image(ui.ASSETS / "sample.svg", width=440, alt="A photo of headphones with a price tag on it")


OTHER = "Something else"

st.set_page_config(page_title="Snap to Sell", page_icon=":material/sell:", layout="wide")
st.html(ui.ASSETS / "style.css")

categories, rules = read_config("categories.yaml"), read_config("rules.yaml")
items = categories["items"]

with st.container(horizontal_alignment="center"):
    page = st.container(width=1080)
with page:
    st.title("Snap to Sell", anchor=False)
    st.markdown("Snap it, say a few words, and get a listing that is ready to post.")
    st.space("small")
    left, right = st.columns(2, gap="large")

# Left side: the photo and what the seller tells us.
with left:
    upload = st.file_uploader("Add a photo of your item", type=["jpg", "jpeg", "png", "webp"],
                              max_upload_size=20, key="photo", on_change=photo_changed)
    note = st.text_area("Tell us about it", placeholder="Sony headphones, used 1 year, works fine",
                        help="The brand, model and age help us find a better price.",
                        max_chars=500, key="note")
    print_area = st.container()
    details = st.container()

if not upload:
    with right:
        show_sample()
    st.stop()

try:
    image = Image.open(upload)
    image.load()
    photo = upload.getvalue()
except (OSError, Image.DecompressionBombError):
    left.error("We couldn't open this photo. Please try another one.", icon=":material/broken_image:")
    st.stop()

try:
    load_clip()
    can_see = True
except OSError:  # no internet, or a failed download: the seller can still pick the item type
    can_see = False

guess = None
with print_area.container(key="print"):
    # Turn sideways phone photos the right way up.
    st.image(ImageOps.exif_transpose(image).convert("RGB"), width="stretch", alt="Your item")
    if can_see:
        ranked = recognise(photo, items)
        guess, _ = classify.choose(ranked, safety.named_items(note, items), categories["min_confidence"])
        if guess:
            st.markdown(f"Looks like: **{guess}**", text_alignment="center")
        else:
            st.markdown(f"We're not sure. Is it this: **{ranked[0][0]}**?", text_alignment="center")

with details:
    names = [*items, OTHER]
    item_name = st.selectbox("Item type", names, index=names.index(guess) if guess else None,
                             placeholder="Pick the item type", key=f"item-{upload.file_id}-{guess}")
    if item_name == OTHER:
        item_name = st.text_input("What is it?", placeholder="Ladder", max_chars=40).strip()
        items = items | {item_name: {"photo": item_name, "no_price": True}}

# Right side: the finished listing.
with right:
    if not item_name or not note.strip():
        missing = "Pick the item type" if not item_name else "Write a few words about it"
        st.subheader("Almost there", anchor=False)
        st.markdown(f"{missing}, and your listing will show up here.")
        show_sample()
        st.stop()
    item = items[item_name]

    other = safety.other_item(note, item_name, items)
    if other:
        st.warning(f'The item type is "{item_name}", but your note is about "{other}". '
                   "Change the photo, the item type or the note.",
                   title="These don't match", icon=":material/compare_arrows:")
        if not st.checkbox("They are the same item, continue", key=f"same-{item_name}-{note}"):
            st.stop()

photo_damaged = can_see and damage_score(photo, item) >= categories["damage_threshold"]
looks_damaged = photo_damaged or safety.says_damaged(note)
# The key changes with the guess, so a new photo or note sets the box again.
damaged = details.checkbox("It's damaged or broken", value=looks_damaged,
                           key=f"damaged-{upload.file_id}-{item_name}-{looks_damaged}")

with right:
    # If the seller unticks the box, trust them over the photo.
    warnings = safety.check(note, item, rules) + safety.check_honesty(note, photo_damaged and damaged)
    if warnings:
        st.warning("\n".join(f"- {w}" for w in warnings) + "\n\nThis is advice. You decide what to post.",
                   title="Check before you post", icon=":material/flag:")

    title, description, questions = writer.write(item_name, item, note)
    if damaged and not safety.says_damaged(note):
        questions.insert(0, "What is broken or damaged?")

    st.subheader("Your listing", anchor=False)
    asking, matches = None, []
    if "risky" in item:
        st.markdown("We don't suggest prices for this type of item.")
    elif "mercari" not in item:
        st.markdown("We don't have enough past sales to suggest a price for this one. "
                    "See what similar items sell for near you.")
        asking = st.number_input("Your price (USD)", min_value=1, value=None, placeholder="Type your price")
    elif not price.MODEL.exists():
        st.error("The price model is missing. Run: python src/price.py")
    else:
        price_note = safety.without_damage_words(note) if damaged else note
        similar_range = None
        if similar.INDEX.exists():
            index = load_saved(similar.INDEX)
            matches, similar_range = similar.find(index, item["mercari"], price_note, item_name), index["range"]
        prices = matches["Price"] if len(matches) else []
        estimate = price.predict(load_saved(price.MODEL), item["mercari"], price_note, prices,
                                 similar_range, damaged)
        st.html(ui.price_tag(estimate))
        st.caption("Estimate (USD) from Mercari listings from 2017 or earlier."
                   + (" Lowered because the item is damaged." if damaged else ""))
        asking = st.number_input("Your price (USD)", min_value=1, value=estimate["typical"])

    title = st.text_input("Title", title)
    description = st.text_area("Description", description, height=130)

    st.markdown("**Ready to copy**")
    listing = f"{title}\n\n{description}" + (f"\n\nPrice: ${asking}" if asking else "")
    st.code(listing, language=None, wrap_lines=True)
    st.caption("Tap or point at the box to see its copy button.")

    st.markdown("**Make it better**")
    st.markdown("\n".join(f"- {q}" for q in questions))

    if len(matches):
        st.markdown("**Similar items sold before**")
        st.html(ui.similar_list(matches))
        st.caption("Matched by name, so their condition may be different.")
