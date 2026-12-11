"""Main data cleaning and validation pipeline for university news datasets."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ضمان عمل الاستيراد سواء تم تشغيل الملف مباشرة أو كوحدة
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from processing.cleaner import clean_article
from processing.validator import validate_article, validate_structure

RAW_SVU_PATH = PROJECT_ROOT / "data" / "raw" / "svu_articles.json"
RAW_SVNU_PATH = PROJECT_ROOT / "data" / "raw" / "svnu_articles.json"

CLEANED_SVU_PATH = PROJECT_ROOT / "data" / "cleaned" / "svu_cleaned.json"
CLEANED_SVNU_PATH = PROJECT_ROOT / "data" / "cleaned" / "svnu_cleaned.json"
REPORT_PATH = PROJECT_ROOT / "data" / "cleaned" / "processing_report.json"


def load_raw_articles(path: Path) -> list[Any]:
    """قراءة ملف JSON الخام فقط دون أي تعديل عليه."""
    if not path.exists():
        raise FileNotFoundError(f"الملف الخام غير موجود: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"تنسيق غير متوقع في {path}: يجب أن يكون الجذر قائمة من المقالات.")
    return data


def save_json(data: Any, path: Path) -> None:
    """حفظ البيانات المنظفة أو التقرير بصيغة UTF-8 مع الحفاظ على العربية."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def process_dataset(
    raw_records: list[Any],
    expected_university: str,
    seen_canonical_urls: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """تنظيف وفحص مجموعة مقالات جامعة واحدة واكتشاف التكرارات والسجلات غير الصالحة."""
    cleaned_valid: list[dict[str, Any]] = []
    invalid_details: list[dict[str, Any]] = []
    duplicate_details: list[str] = []

    duplicate_count = 0
    invalid_count = 0
    missing_dates = 0
    missing_titles = 0
    empty_content = 0

    for idx, raw_record in enumerate(raw_records):
        # فحص البنية الخام أولاً قبل التنظيف
        if not validate_structure(raw_record):
            invalid_count += 1
            missing_titles += 1
            empty_content += 1
            missing_dates += 1
            invalid_details.append({"index": idx, "errors": ["invalid_raw_structure"]})
            continue

        cleaned = clean_article(raw_record)
        validation = validate_article(cleaned, expected_university=expected_university)

        if validation["missing_title"]:
            missing_titles += 1
        if validation["empty_content"]:
            empty_content += 1

        if not validation["is_valid"]:
            invalid_count += 1
            if validation["missing_date"]:
                missing_dates += 1
            invalid_details.append(
                {
                    "index": idx,
                    "url": cleaned.get("url"),
                    "errors": validation["errors"],
                }
            )
            continue

        # اكتشاف المقالات المكررة اعتماداً على الرابط المرجعي الموحد
        canon_url = cleaned["canonical_url"]
        if canon_url in seen_canonical_urls:
            duplicate_count += 1
            duplicate_details.append(canon_url)
            continue

        seen_canonical_urls.add(canon_url)
        if validation["missing_date"]:
            missing_dates += 1

        cleaned_valid.append(cleaned)

    stats = {
        "university": expected_university,
        "input_articles": len(raw_records),
        "valid_articles": len(cleaned_valid),
        "invalid_articles": invalid_count,
        "duplicate_articles": duplicate_count,
        "missing_dates": missing_dates,
        "missing_titles": missing_titles,
        "empty_content": empty_content,
        "invalid_details": invalid_details[:20],
        "duplicate_urls_sample": duplicate_details[:20],
    }
    return cleaned_valid, stats


def run_processing(
    raw_svu_path: Path = RAW_SVU_PATH,
    raw_svnu_path: Path = RAW_SVNU_PATH,
    cleaned_svu_path: Path = CLEANED_SVU_PATH,
    cleaned_svnu_path: Path = CLEANED_SVNU_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    """تنفيذ خط معالجة البيانات الكامل للجامعتين وحفظ الملفات المنظفة وتقرير المعالجة."""
    raw_svu = load_raw_articles(raw_svu_path)
    raw_svnu = load_raw_articles(raw_svnu_path)

    seen_canonical_urls: set[str] = set()

    svu_cleaned, svu_stats = process_dataset(
        raw_svu, expected_university="جامعة جنوب الوادي", seen_canonical_urls=seen_canonical_urls
    )
    svnu_cleaned, svnu_stats = process_dataset(
        raw_svnu,
        expected_university="جامعة جنوب الوادي الأهلية",
        seen_canonical_urls=seen_canonical_urls,
    )

    save_json(svu_cleaned, cleaned_svu_path)
    save_json(svnu_cleaned, cleaned_svnu_path)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_input_articles": svu_stats["input_articles"] + svnu_stats["input_articles"],
        "valid_articles": svu_stats["valid_articles"] + svnu_stats["valid_articles"],
        "invalid_articles": svu_stats["invalid_articles"] + svnu_stats["invalid_articles"],
        "duplicate_articles": svu_stats["duplicate_articles"] + svnu_stats["duplicate_articles"],
        "missing_dates": svu_stats["missing_dates"] + svnu_stats["missing_dates"],
        "missing_titles": svu_stats["missing_titles"] + svnu_stats["missing_titles"],
        "empty_content": svu_stats["empty_content"] + svnu_stats["empty_content"],
        "articles_per_university": {
            "جامعة جنوب الوادي": svu_stats["valid_articles"],
            "جامعة جنوب الوادي الأهلية": svnu_stats["valid_articles"],
        },
        "outputs": {
            "svu_cleaned": str(cleaned_svu_path),
            "svnu_cleaned": str(cleaned_svnu_path),
        },
        "universities": {
            "svu": svu_stats,
            "svnu": svnu_stats,
        },
    }

    save_json(report, report_path)
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    report = run_processing()
    print("=== تقرير تنظيف ومعالجة البيانات (Phase 2) ===")
    print(f"إجمالي المقالات المدخلة: {report['total_input_articles']}")
    print(f"المقالات الصالحة: {report['valid_articles']}")
    print(f"المقالات غير الصالحة: {report['invalid_articles']}")
    print(f"المقالات المكررة: {report['duplicate_articles']}")
    print(f"التواريخ المفقودة: {report['missing_dates']}")
    print(f"العناوين المفقودة: {report['missing_titles']}")
    print(f"المحتوى الفارغ: {report['empty_content']}")
    print(f"المقالات لكل جامعة: {report['articles_per_university']}")


if __name__ == "__main__":
    main()
