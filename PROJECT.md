# Snap to Sell: project brief

## 1. Who I am and why I am building this
- Final-year B.Tech CSE student (AI and Data Science), graduating April 2027.
- This is a portfolio project for internship and job applications, especially marketplace companies such as Mercari.
- I must be able to explain every part of it in an interview. Teach me as you build.

## 2. What the app does
A seller uploads one photo of a used item and types a short note.

Example input: photo of headphones + "used 1 year, works fine"

The app returns:
1. Item type (for example, headphones)
2. Suggested title
3. Suggested description
4. Price range (low, typical, high)
5. A warning if the item looks banned or suspicious

The seller can edit the title, description and price before copying them.

## 3. Scope of version 1
In: one photo, English only, a single-page web app running on my laptop.
Out (for now): login, database, payments, real marketplace posting, mobile app, cloud deployment.

## 4. Technology
- Python, Streamlit for the UI
- Item type: pretrained CLIP, zero-shot, with a list of categories kept in a config file
- Price: scikit-learn, TF-IDF + Ridge as the baseline
- Title and description: a free local LLM if my laptop can run it, with a plain template as fallback
- Warnings: keyword and category rules in a config file
- pytest for tests, git for version control

Suggest a change if you see a better choice, explain why, and wait for my answer.

## 5. Data
- File: data/train.tsv from Kaggle "Mercari Price Suggestion Challenge".
- Check the columns yourself before writing code.
- Prices are old US dollar prices. Label them "estimate (USD)" in the app.
- Never commit the dataset or large model files to git.

## 6. How each part should behave
**Item type**
- Show the top guess with its confidence.
- If confidence is low, ask the user to pick the category.

**Price model**
- Train on log price. Split into train, validation and test sets with a fixed seed.
- Report RMSLE and compare against a "median price per category" baseline.
- Turn the prediction into a range using validation errors, and explain how.
- The model uses the item name, note or description, category and condition if available. At prediction time, use only what the app really has.
- Map CLIP categories to the dataset's categories in the config file.

**Title and description**
- Use only the item type and what the user typed.
- Never invent brand, age, condition, accessories or warranty.
- If something important is missing, list it as a question for the seller.

**Warnings**
- Examples: weapons, medicines, alcohol, tobacco, counterfeit words such as "replica" or "first copy", requests to pay outside the platform.
- Say why the warning appeared. It is advice, not a final decision.

## 7. Suggested structure
    snap-to-sell/
      app.py              Streamlit UI
      src/classify.py     photo to item type
      src/price.py        training and prediction
      src/writer.py       title and description
      src/safety.py       warning rules
      config/             categories and rules
      scripts/train.py
      tests/
      data/               not committed
      models/             not committed
      README.md
      requirements.txt

## 8. Build order
1. Check my computer (OS, Python, RAM, GPU). Set up the environment and git.
2. Explore the data and clean it.
3. Price baseline and evaluation.
4. Photo classification.
5. Title and description writer.
6. Warning rules.
7. Streamlit app joining everything.
8. Tests, README, and a short demo script.

## 9. Working rules
- Start by showing me a plan. Wait for my approval.
- Do one step at a time. Run it, show me the result, then explain it in simple words.
- After each step, ask me 2 or 3 questions to check that I understood.
- Ask before installing anything large or anything that costs money.
- Commit after each working step.
- Do not make up numbers. Report only results you actually ran.

## 10. Version 1 is done when
- The app runs with one command and handles my photo and note from start to finish.
- Price error is reported and compared with the baseline.
- At least 20 test items are checked for wrong item type and invented details, with results written down.
- README explains setup, design choices, results and limits.

## 11. Later versions (do not build yet)
- Similar-item search to explain the price
- Asking the seller questions before writing
- Evaluation dashboard (price error, wrong categories, invented details, speed, cost)
- Multiple photos and damage grading
- Buyer chat drafts
- English and Japanese listings
