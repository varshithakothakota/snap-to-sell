# Snap to Sell

Upload one photo of a used item, type a short note, and get a title, description,
price range and a warning if the item looks risky. Runs on a laptop, no GPU needed.

## Setup (Windows)

1. `python -m venv .venv`
2. `.venv\Scripts\python -m pip install -r requirements.txt`
3. Put `train.tsv.7z` from Kaggle's "Mercari Price Suggestion Challenge" in `Data/`, then extract it:
   `.venv\Scripts\python -m py7zr x Data/train.tsv.7z Data`
4. Clean the data: `.venv\Scripts\python src/data.py`
5. Train the price model (about a minute): `.venv\Scripts\python src/price.py`
6. Build the similar-listing search (after step 5): `.venv\Scripts\python -m src.similar`
7. Download the photo model (about 156 MB): `.venv\Scripts\python src/classify.py`

Run the app: `.venv\Scripts\python -m streamlit run app.py`

Run the tests: `.venv\Scripts\python -m pytest`

Without step 6 the app hides similar listings. Without step 7 you pick the item type yourself.

## How it works

| Part | How | Why |
|---|---|---|
| Item type | CLIP compares the photo with a list of item types, without training | The dataset has no photos to train on |
| Price | TF-IDF + Ridge regression on log price | Fast, small and easy to explain |
| Title, description | A template using only the item type and the note | It cannot invent details |
| Similar listings | TF-IDF on listing names, closest matches in the same category | Shows real prices behind the estimate and improves it |
| Damage | CLIP compares "damaged X" with "new X", and the note is checked for contradictions | A broken item should not get a normal price |
| Warning | Word lists in `config/rules.yaml` | Every warning has a clear reason |

**Price range.** On validation listings with short text, I measured how far the prediction was
from the real price. The range keeps the middle 80% of those errors, which works out to
about 0.52 to 2.06 times the typical price.

**Short notes.** The dataset has long descriptions, but the app gets short notes. So the model
is trained on a mix of full listings, names only, and the first 5 words of descriptions.

## Results

400,000 random cleaned listings, split 80/10/10 with a fixed seed. RMSLE on the 40,000 test
listings (lower is better):

| | RMSLE |
|---|---|
| Baseline: median price of the category | 0.652 |
| Model, full listing | 0.526 |
| Model, name only | 0.538 |
| Model, first 5 words of the description | 0.601 |

The real price was inside the range 82.6% of the time (name only) and 77.8% (first 5 words).

### Similar listings

When the search finds similar listings, the price moves 30% of the way (on the log scale) to
their middle price. I chose 30% on validation listings: 50% was slightly better for notes that
name the product, but made vague notes slightly worse. The range was measured again for the
blended price (about 0.52 to 2.01 times the typical price).

RMSLE on 3,000 test listings for each note style, counting only those with a match:

| Note style | With a match | Model alone | Blended |
|---|---|---|---|
| Name only | 2,759 | 0.553 | 0.520 |
| First 5 words of the description | 1,944 | 0.621 | 0.607 |

The real price was inside the range 82.7% (name only) and 77.0% (first 5 words) of the time.
Without a match, the app uses the model alone, as in the first table.

### Photos

Tried on 10 clear, well-lit photos of different items.

- **First try: 8 of 10 correct.** The two misses were not in the item list. Glasses were called
  "Sunglasses" (72% confident). A water bottle got no confident guess, so the app asked the seller.
- After adding "Glasses" and "Water bottle" to the list, all 10 are correct. This is not a fair
  accuracy score, because the list was changed after seeing these photos.

Each photo was also run through the whole app with a short note. None of the 10 titles or
descriptions contained details that were not in the item type or the note.

### Damage

- **Photo check:** tried on 10 photos of good items and 1 of badly broken headphones. The broken
  pair was flagged and none of the 10 good ones were. The cut-off was chosen using these same photos,
  so this shows it can work, not how accurate it is.
- **Price:** in the dataset, 1,439 listings rated "poor" sold for about 55% of our estimate
  (middle 80%: 0.25 to 1.37 times). The app uses these numbers when an item is marked as damaged.
- **Notes:** the app warns if a note says both "brand new" and "used", or if the photo looks
  damaged and the note does not say so.

## Limits

- The damage check has seen only one broken item. Small scratches or cracks will probably be missed.
- Prices come from old US listings (the data file is from 2017).
- The range is wide, because a short note says little about an item. Naming the brand and model helps.
- Some Mercari categories mix cheap accessories with the main item, so items like TVs and laptops
  can be priced too low.
- Each item type maps to one Mercari category, so for example all jackets use women's jackets.
- An item missing from the list can get a confident wrong answer, so the seller can always change it.
- Ten photos is a small test, and messy real-life photos may do worse.
- Similar listings match words, not photos, and ignore condition. Rare brands may find nothing.
- Warnings only catch listed words and item types. They are advice, not a decision.
