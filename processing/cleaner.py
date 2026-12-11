"""Data cleaning and normalization utilities for university news articles."""

import html
import re
from datetime import date
from typing import Any, Optional
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from bs4 import BeautifulSoup

# خريطة تحويل الأرقام الهندية/العربية الشرقية إلى أرقام إنجليزية قياسية
ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# خريطة أسماء الأشهر العربية لتوحيد التواريخ عند الحاجة
ARABIC_MONTHS = {
    "يناير": 1,
    "فبراير": 2,
    "مارس": 3,
    "أبريل": 4,
    "ابريل": 4,
    "مايو": 5,
    "يونيو": 6,
    "يونية": 6,
    "يوليو": 7,
    "يولية": 7,
    "أغسطس": 8,
    "اغسطس": 8,
    "سبتمبر": 9,
    "أكتوبر": 10,
    "اكتوبر": 10,
    "نوفمبر": 11,
    "ديسمبر": 12,
}

# أحرف التحكم الخفية التي لا تؤثر في المعنى ولكنها تسبب مشاكل في المعالجة اللاحقة
INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]")
HTML_TAG_HINT_RE = re.compile(r"<[a-zA-Z/!][^>]*>")


def strip_html_tags(text: str) -> str:
    """إزالة أي وسوم HTML متبقية وفك ترميز كيانات HTML مع الحفاظ على النص العربي."""
    if not text:
        return ""
    unescaped = html.unescape(text)
    if HTML_TAG_HINT_RE.search(unescaped):
        soup = BeautifulSoup(unescaped, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        for br in soup.find_all("br"):
            br.replace_with("\n")
        for blk in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"]):
            blk.append("\n")
        unescaped = soup.get_text()
    return unescaped


def clean_arabic_text(text: Optional[str], single_line: bool = False) -> str:
    """تنظيف المسافات الزائدة والأسطر الفارغة دون تغيير معنى النص العربي الأصلي."""
    if not text or not isinstance(text, str):
        return ""

    cleaned = strip_html_tags(text)
    cleaned = INVISIBLE_CHARS_RE.sub("", cleaned)
    cleaned = cleaned.replace("\xa0", " ")

    if single_line:
        return re.sub(r"\s+", " ", cleaned).strip()

    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in cleaned.splitlines()]
    non_empty_lines = [line for line in lines if line]
    return "\n".join(non_empty_lines)


def normalize_date(raw_date: Optional[Any]) -> Optional[str]:
    """توحيد تاريخ النشر إلى صيغة YYYY-MM-DD والتحقق من صحته التقويمية."""
    if not raw_date or not isinstance(raw_date, str):
        return None

    text = clean_arabic_text(raw_date, single_line=True).translate(ARABIC_INDIC_DIGITS)
    if not text:
        return None

    # 1. صيغة YYYY-MM-DD أو YYYY/MM/DD
    iso_match = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if iso_match:
        year, month, day = map(int, iso_match.groups())
        return _format_valid_date(year, month, day)

    # 2. صيغة DD/MM/YYYY أو DD-MM-YYYY
    dmy_match = re.fullmatch(r"(\d{1,2})[-/](\d{1,2})[-/](\d{4})", text)
    if dmy_match:
        day, month, year = map(int, dmy_match.groups())
        return _format_valid_date(year, month, day)

    # 3. صيغة عربية مثل: 10, ديسمبر 2026
    ar_text = text.replace("،", " ").replace(",", " ")
    ar_match = re.search(r"(\d{1,2})\s+([^\s\d]+)\s+(\d{4})", ar_text)
    if ar_match:
        day = int(ar_match.group(1))
        month = ARABIC_MONTHS.get(ar_match.group(2).strip())
        year = int(ar_match.group(3))
        if month:
            return _format_valid_date(year, month, day)

    return None


def _format_valid_date(year: int, month: int, day: int) -> Optional[str]:
    """التحقق من صحة اليوم والشهر والسنة وإرجاع التاريخ بصيغة YYYY-MM-DD."""
    try:
        valid = date(year, month, day)
        return valid.isoformat()
    except ValueError:
        return None


def canonicalize_url(url: Optional[Any]) -> str:
    """توحيد الرابط المرجعي لاكتشاف المقالات المكررة بدقة."""
    if not url or not isinstance(url, str):
        return ""

    cleaned = url.strip()
    if not cleaned:
        return ""

    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]

    # توحيد المسار بفك الترميز وإعادة ترميزه بشكل موحد مع إزالة الشرطة المائلة الزائدة
    decoded_path = unquote(parts.path)
    normalized_path = quote(decoded_path, safe="/")
    if normalized_path != "/" and normalized_path.endswith("/"):
        normalized_path = normalized_path.rstrip("/")

    return urlunsplit((scheme, netloc, normalized_path, parts.query, ""))


def clean_article(raw_article: dict[str, Any]) -> dict[str, Any]:
    """إنشاء نسخة منظفة وموحدة من سجل المقال دون تعديل البيانات الأصلية."""
    raw_url = raw_article.get("url")
    cleaned_url = raw_url.strip() if isinstance(raw_url, str) else ""
    canonical_url = canonicalize_url(cleaned_url)

    raw_img = raw_article.get("image_url")
    cleaned_img = raw_img.strip() if isinstance(raw_img, str) and raw_img.strip() else None

    raw_category = raw_article.get("category")
    cleaned_category = (
        clean_arabic_text(raw_category, single_line=True) or None
        if isinstance(raw_category, str)
        else None
    )

    raw_author = raw_article.get("author")
    cleaned_author = (
        clean_arabic_text(raw_author, single_line=True) or None
        if isinstance(raw_author, str)
        else None
    )

    return {
        "university": clean_arabic_text(raw_article.get("university"), single_line=True),
        "title": clean_arabic_text(raw_article.get("title"), single_line=True),
        "content": clean_arabic_text(raw_article.get("content"), single_line=False),
        "published_date": normalize_date(raw_article.get("published_date")),
        "url": cleaned_url,
        "canonical_url": canonical_url,
        "category": cleaned_category,
        "author": cleaned_author,
        "image_url": cleaned_img,
    }
