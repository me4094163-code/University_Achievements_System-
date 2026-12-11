import re

from retrieval.text import normalize_arabic as normalize


def classify_document(item):
    """
    Classify a document by the university it discusses.

    Returns:
        SVU_ONLY
        SVNU_ONLY
        BOTH
        UNKNOWN
    """

    title = normalize(item.get("title", ""))
    body = normalize(item.get("text", ""))

    # العنوان له أولوية أكبر من محتوى المقال
    text = title + " " + title + " " + body

    # ذكر صريح للجامعة الأهلية
    svnu_patterns = [
        r"جامعه جنوب الوادي الاهليه",
        r"جامعه جنوب الوادي الاهلي",
        r"جنوب الوادي الاهليه",
    ]

    # ذكر صريح للجامعة الحكومية
    svu_patterns = [
        r"جامعه جنوب الوادي الحكوميه",
        r"جامعه قنا الحكوميه",
    ]

    has_svnu = any(
        re.search(pattern, text)
        for pattern in svnu_patterns
    )

    has_svu = any(
        re.search(pattern, text)
        for pattern in svu_patterns
    )

    if has_svu and has_svnu:
        return "BOTH"

    if has_svnu:
        return "SVNU_ONLY"

    if has_svu:
        return "SVU_ONLY"

    return "UNKNOWN"


def belongs_to_university(item, university):
    # Indexed chunks already carry the university assigned by the validated split.
    # Trust that authoritative metadata before falling back to text heuristics.
    item_university = normalize(item.get("university", "")).upper()
    requested = str(university).upper()
    if item_university in {"SVU", "SVNU"}:
        return item_university == requested

    classification = classify_document(item)

    if university.lower() == "svu":
        return classification in ("SVU_ONLY", "BOTH")

    if university.lower() == "svnu":
        return classification in ("SVNU_ONLY", "BOTH")

    raise ValueError("University must be svu or svnu")
