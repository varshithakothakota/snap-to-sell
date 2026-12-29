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
