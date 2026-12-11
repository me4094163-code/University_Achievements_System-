"""Validation utilities for cleaned university news articles."""

import re
from typing import Any, Optional
from urllib.parse import urlsplit

# الحقول الأساسية المطلوبة في كل سجل مقال بعد التنظيف
REQUIRED_FIELDS = (
    "university",
    "title",
    "content",
    "published_date",
    "url",
    "category",
    "author",
    "image_url",
)

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_valid_url(url: Optional[Any]) -> bool:
    """التحقق من صحة صيغة الرابط (http/https ونطاق صحيح دون مسافات)."""
    if not url or not isinstance(url, str):
        return False
    stripped = url.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        return False
    parts = urlsplit(stripped)
    if parts.scheme.lower() not in ("http", "https"):
        return False
    if not parts.netloc or "." not in parts.netloc:
        return False
    return True


def validate_structure(article: Any) -> bool:
    """التحقق من أن السجل عبارة عن قاموس يحتوي على البنية الأساسية المتوقعة."""
    if not isinstance(article, dict):
        return False
    return all(field in article for field in REQUIRED_FIELDS)


def validate_article(
    article: Any,
    expected_university: Optional[str] = None,
) -> dict[str, Any]:
    """التحقق الشامل من صلاحية المقال واكتشاف العناوين أو النصوص أو التواريخ المفقودة."""
    errors: list[str] = []

    if not validate_structure(article):
        return {
            "is_valid": False,
            "errors": ["invalid_structure"],
            "missing_title": True,
            "empty_content": True,
            "missing_date": True,
            "invalid_url": True,
        }

    university = (article.get("university") or "").strip()
    title = (article.get("title") or "").strip()
    content = (article.get("content") or "").strip()
    url = article.get("url")
    published_date = article.get("published_date")

    missing_university = not university or (
        expected_university is not None and university != expected_university
    )
    missing_title = not title
    empty_content = not content
    invalid_url = not is_valid_url(url)
    missing_date = not (isinstance(published_date, str) and bool(ISO_DATE_RE.match(published_date)))

    if missing_university:
        errors.append("invalid_or_missing_university")
    if missing_title:
        errors.append("missing_title")
    if empty_content:
        errors.append("empty_content")
    if invalid_url:
        errors.append("invalid_url")

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "missing_title": missing_title,
        "empty_content": empty_content,
        "missing_date": missing_date,
        "invalid_url": invalid_url,
    }
