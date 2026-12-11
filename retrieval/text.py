"""Shared Arabic text normalization used by routing, filtering and BM25."""
from __future__ import annotations

import re

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_ALEF = re.compile(r"[أإآٱ]")
_SPACES = re.compile(r"\s+")


def normalize_arabic(text: object) -> str:
    """Lowercase, strip diacritics/tatweel and unify alef, yaa and taa marbuta."""
    text = _TASHKEEL.sub("", str(text or "").lower()).replace("ـ", "")
    text = _ALEF.sub("ا", text).replace("ى", "ي").replace("ة", "ه")
    return _SPACES.sub(" ", text).strip()
