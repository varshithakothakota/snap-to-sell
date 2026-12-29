# Snap to Sell: project brief (MVP)

## 1. Who I am and why I am building this
- Final-year B.Tech CSE student (AI and Data Science), graduating April 2027.
- This is a small MVP for a portfolio, to show in internship and job applications (marketplace companies such as Mercari).
- Keep it simple. I must be able to explain every part in an interview. Teach me as you build.

## 2. What the app does
A seller uploads one photo of a used item and types a short note.

Example input: photo of headphones + "used 1 year, works fine"

The app shows:
1. Item type (for example, headphones), with confidence
2. Suggested title
3. Suggested description
4. Price range (low, typical, high), labeled "estimate (USD)"
5. A warning if the item looks banned or suspicious
6. Similar old listings with their prices (added after version 1)

The seller can edit the title, description and price before copying them.

## 3. Scope of version 1 (MVP)
In: one photo, one short text note, English only, one Streamlit web page running on my laptop with one run command.
Out: login, database, payments, real marketplace posting, mobile app, cloud deployment, local LLM, brand and condition fields, shipping, multiple photos, separate training scripts.

## 4. Technology
- Python, Streamlit for the page
- Item type: pretrained CLIP, zero-shot (no training), with a list of categories in a config file
- Price: scikit-learn, TF-IDF + Ridge on log price
- Title and description: plain template
- Warnings: keyword and category rules in a config file
- pytest for a few tests, git for version control

Suggest a change if you see a better choice, explain why, and wait for my answer.

## 5. Data
- File: Data/train.tsv (extract from Data/train.tsv.7z) from Kaggle "Mercari Price Suggestion Challenge".
- Check the columns yourself before writing code.
- Drop rows with zero or missing prices before training.
- Prices are old US dollar prices. Label them "estimate (USD)" in the app.
- Never commit the dataset or model files to git, except models/price.joblib (0.3 MB), which the online app needs.

## 6. How each part should behave
**Item type**
- Show the top guess with its confidence.
- If confidence is low, ask the user to pick the category.

**Price model**
- Train on log price. Split into train, validation and test with a fixed seed. Compute category medians from the training set only.
- Input: the item type and the seller's note only. Do not use brand, condition or shipping, because the app does not have them.
- Report RMSLE and compare against a "median price per category" baseline.
- Turn the prediction into a range using validation errors, and explain how.
- Test on short inputs too (the app gets short notes; the dataset has long descriptions) and report how much worse it gets.

**Title and description**
- Use only the item type and what the user typed.
- Never invent brand, age, condition, accessories or warranty.
- If something important is missing, list it as a question for the seller.

**Warnings**
- Examples: weapons, medicines, alcohol, tobacco, counterfeit words such as "replica" or "first copy", requests to pay outside the platform.
- Say why the warning appeared. It is advice, not a final decision.

## 7. Suggested structure
    Snap to Sell/
      app.py              Streamlit page
      src/classify.py     photo to item type
      src/price.py        price model
      src/writer.py       title and description
      src/safety.py       warning rules
      config/             categories and warning rules
      tests/
      Data/               not committed
      models/             not committed
      README.md
      requirements.txt

## 8. Build order
1. Check my computer. Set up the environment and git. (Done.)
2. Extract and explore the data, and clean it.
3. Price baseline and evaluation.
4. Photo classification (CLIP, zero-shot). Ask me before downloading the model, and tell me its size.
5. Title and description template.
6. Warning rules.
7. Streamlit page joining everything.
8. A few tests, README, and a short demo.

## 9. Working rules
- Start by showing me a plan. Wait for my approval.
- Do one step at a time. Run it, show me the result, then explain it in simple words.
- After each step, ask me 2 or 3 questions to check that I understood.
- Ask before installing anything large or anything that costs money.
- Commit after each working step.
- Do not make up numbers. Report only results you actually ran.

## 10. Version 1 is done when
- The app runs with one command and handles my photo and note from start to finish, showing item type, title, description, price range and warning.
- Price error is reported and compared with the baseline.
- The photo step is tried on about 10 of my own photos, and the accuracy is written down.
- README explains setup, design choices, results and limits, in a page or two.

## 11. Later versions (do not build yet)
- Local LLM for better titles and descriptions
- Asking the seller questions before writing
- Multiple photos, damage grading, buyer chat drafts, English and Japanese listings
