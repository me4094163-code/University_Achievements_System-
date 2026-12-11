"""Detect which university a question is about."""
from __future__ import annotations

from retrieval.text import normalize_arabic

# National (private) university is checked first because its name contains the public one's.
_NATIONAL = ["جامعة جنوب الوادي الأهلية", "الجامعة الأهلية", "جنوب الوادي الأهلية", "الأهلية", "svnu",
             "south valley national"]
_GOVERNMENT = ["جامعة جنوب الوادي الحكومية", "الجامعة الحكومية", "جامعة جنوب الوادي", "جامعة قنا",
               "جنوب الوادي", "svu", "south valley university", "qena university"]

NATIONAL_KEYWORDS = [normalize_arabic(k) for k in _NATIONAL]
GOVERNMENT_KEYWORDS = [normalize_arabic(k) for k in _GOVERNMENT]


def detect_university(query: str) -> str:
    """Return 'svnu' or 'svu', or raise ValueError when the question names neither."""
    q = normalize_arabic(query)
    if any(k in q for k in NATIONAL_KEYWORDS):
        return "svnu"
    if any(k in q for k in GOVERNMENT_KEYWORDS):
        return "svu"
    raise ValueError("لم يتم تحديد الجامعة. حدد جامعة جنوب الوادي الحكومية أو الأهلية.")
