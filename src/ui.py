"""Small pieces of HTML for the page. Text is escaped, because listing names can hold anything."""
from html import escape
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def price_tag(estimate):
    return (f'<div class="tag-wrap"><div class="tag"><p>Suggested price</p>'
            f'<p class="price">${estimate["typical"]}</p>'
            f'<p>Most sell for ${estimate["low"]} to ${estimate["high"]}</p></div></div>')


def similar_list(matches):
    rows = "".join(f'<div role="listitem"><span>{escape(name)}</span><b>${cost:.0f}</b></div>'
                   for name, cost in matches.itertuples(index=False))
    return f'<div class="finds" role="list">{rows}</div>'
