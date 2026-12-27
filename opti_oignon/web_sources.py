"""What an answer keeps of its turn's web search: the pages its prompt held, each by number, title and address.

The results of a turn's web search reach the model numbered, and the answer cites them as ``[1]``; without the list
those numbers name nothing. The answer keeps each page's number, its title and its address, never its excerpt: what
the page said stays in the turn it served. The list is closed: whole numbers from one, a title of one line and
bounded, an ``http`` or ``https`` address and nothing else, ``LIMIT`` pages at most. A page whose address is not one
is left out, and the others keep their numbers.

An address says what was looked for: the conversation's store keeps this list encrypted as it keeps the turns' words
(``conversation._sealed_metadata``)."""
import re
from urllib.parse import urlsplit

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

# The key an answer's metadata and the turn's results keep the list under.
KEY = "web_sources"

LIMIT = 10
TITLE_LIMIT = 200
URL_LIMIT = 2000

# What no title or address may carry: control characters, and the marks that
# reorder or hide what is read around them.
_UNSEEN = re.compile("[\x00-\x20\x7f-\xa0\u061c\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff]")


def _title(value) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(_UNSEEN.sub(" ", value).split())[:TITLE_LIMIT]


def _url(value) -> str | None:
    """An ``http`` or ``https`` address with a host and no login in it, or None."""
    if not isinstance(value, str) or not value or len(value) > URL_LIMIT or _UNSEEN.search(value) or "\\" in value:
        return None
    try:
        parts = urlsplit(value)
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not host or "@" in parts.netloc:
        return None
    return value


def sources(pages) -> list[dict]:
    """The list an answer keeps, from ``(number, title, address)`` as the turn numbered them."""
    return clean([{"n": n, "title": title, "url": url} for n, title, url in pages]) or []


def clean(value) -> list[dict] | None:
    """A stored list read back in its closed shape: an entry outside it is left out; None when none is left."""
    if not isinstance(value, list):
        return None
    kept, seen = [], set()
    for entry in value:
        if not isinstance(entry, dict):
            continue
        n, url = entry.get("n"), _url(entry.get("url"))
        if type(n) is not int or n < 1 or n in seen or url is None:
            continue
        seen.add(n)
        kept.append({"n": n, "title": _title(entry.get("title")), "url": url})
        if len(kept) == LIMIT:
            break
    return kept or None
