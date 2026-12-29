"""Warnings: simple word and item-type rules from config/rules.yaml."""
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
