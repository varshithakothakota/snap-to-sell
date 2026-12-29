"""Title and description from a template. Only uses the item type and the note."""
import re

MAX_TITLE = 60

# If the note has none of these words, ask the seller about it.
QUESTIONS = [
    (r"\b(new|old|used|year|years|yr|yrs|month|months|week|weeks)\b", "How old is it, or how long was it used?"),
    (r"\b(new|works?|working|good|great|excellent|fine|mint|fair|poor|scratch\w*|damage\w*|broken|crack\w*|worn|stain\w*|torn|condition)\b",
     "What condition is it in? Any damage?"),
]
SIZE = (r"(?<!')\b(size|xs|s|m|l|xl|xxl|small|medium|large|uk|us|eu)\b", "What size is it?")


def tidy(text):
    text = " ".join(text.split())
    return text[:1].upper() + text[1:]


def write(item_name, item, note):
    """Return title, description and a list of questions for the seller."""
    note = tidy(note)
    first_part = re.split(r"[,.;!?](?:\s|$)", note)[0].strip()
    if not first_part:
        title = item_name
    elif item_name.lower() in first_part.lower():
        title = first_part  # the note already names the item
    else:
        title = f"{item_name} - {first_part}"
    if len(title) > MAX_TITLE:
        title = title[:MAX_TITLE + 1].rsplit(" ", 1)[0].rstrip(" -,")

    description = f"{item_name} for sale."
    if note:
        description += "\n\n" + note + ("" if note[-1] in ".!?" else ".")

    checks = QUESTIONS + ([SIZE] if item.get("needs_size") else [])
    questions = [q for words, q in checks if not re.search(words, note, re.I)]
    # Code cannot reliably tell whether a brand is named, so always ask.
    questions.append("Did you mention the brand and model, if you know them?")
    return title, description, questions
