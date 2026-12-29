"""Warnings: word and item-type rules from config/rules.yaml, and notes that do not add up."""
import re


def pattern(words):
    return re.compile(r"(?<!\w)(" + "|".join(map(re.escape, words)) + r")(?!\w)", re.I)


def check(note, item, rules):
    """Return a list of reasons. An empty list means no rule matched."""
    warnings = []
    if item.get("risky"):
        warnings.append(f"Item type: {item['risky']}")
    text = pattern(rules["ignore"]).sub(" ", " ".join(note.split()))
    for rule in rules["rules"]:
        match = pattern(rule["words"]).search(text)
        if match:
            warnings.append(f'Your note says "{match.group()}". {rule["reason"]}')
    return warnings


DAMAGE = re.compile(r"\b(broken|damaged|cracked|torn|faulty|for parts|parts only|not working"
                    r"|(doesn't|does not|don't|do not) work)\b", re.I)
NO_DAMAGE = re.compile(r"\b(not|isn't|never|nothing|no|without)\s+(\w+\s+)?(broken|damaged|cracked|torn|faulty)\b", re.I)
NEW = re.compile(r"\b(brand new|never used|never worn|not used|unused|unworn|unopened|sealed)\b", re.I)
USED = re.compile(r"\b(used|worn)\b", re.I)
BOUGHT_NEW = re.compile(r"\b(bought|purchased|got)\s+(it\s+|them\s+)?brand new\b", re.I)


def says_damaged(note):
    return bool(DAMAGE.search(NO_DAMAGE.sub(" ", note)))


def without_damage_words(note):
    """For the price: the damage is already counted once, so do not count the words too."""
    return DAMAGE.sub(" ", note)


def check_honesty(note, photo_damaged):
    """Warn if the note contradicts itself or the photo."""
    warnings = []
    note = " ".join(note.split())
    new = NEW.search(BOUGHT_NEW.sub(" ", note))
    used = USED.search(NEW.sub(" ", note))  # so "never used" does not count as "used"
    if new and used:
        warnings.append(f'Your note says both "{new.group()}" and "{used.group()}". Buyers may see this as misleading.')
    if photo_damaged and not says_damaged(note):
        claim = f'your note says "{new.group()}"' if new else "your note does not mention it"
        warnings.append(f"The item looks damaged in the photo, but {claim}.")
    return warnings


def item_words(name, item):
    """All the names of an item, with simple plurals: Sofa -> sofa, sofas, couch, ..."""
    words = [w.strip() for w in name.lower().split(" or ")] + item.get("words", [])
    return {form for w in words for form in (w, w + "s", w.removesuffix("s"))}


def main_words(note, items):
    """Item names found in the note. "phone with case" is about the phone, not the case."""
    note = re.split(r"\b(?:with|for|includes|including|comes)\b", note.lower())[0]
    every = set().union(*(item_words(n, i) for n, i in items.items()))
    # Longest first, so "phone case" is not read as "phone".
    return pattern(sorted(every, key=len, reverse=True)).findall(note)


def named_items(note, items):
    """The items the note could be about."""
    words = set(main_words(note, items))
    return {n for n, i in items.items() if words & item_words(n, i)}


def other_item(note, item_name, items):
    """Return the word for a different item if the note is about that instead, or None."""
    words = main_words(note, items)
    return words[0] if words and item_name not in named_items(note, items) else None
