"""Step 1: تقطيع المستندات إلى قطع متداخلة (chunks) لكل جامعة.

المدخلات: ملفات JSONL الخاصة بالجامعتين (SVU و SVNU) فقط.
المخرجات: قائمة قطع بالبيانات الوصفية جاهزة للتضمين والفهرسة.
"""

import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ملاحظة: doc_id يعيد استخدام document_id الذي أنشأه documents/metadata.py (لا يُعاد توليده هنا)

GOVERNMENT_INPUT = PROJECT_ROOT / "data" / "processed" / "government" / "government_documents.jsonl"
NATIONAL_INPUT = PROJECT_ROOT / "data" / "processed" / "national" / "national_documents.jsonl"
SPLIT_REPORT = PROJECT_ROOT / "data" / "processed" / "split_validation_report.json"

# الجامعات المفهرسة: الرمز -> ملف المدخلات
UNIVERSITY_INPUTS = {"svu": GOVERNMENT_INPUT, "svnu": NATIONAL_INPUT}

CHUNK_SIZE = 800   # الحد الأقصى لطول القطعة بالأحرف
OVERLAP = 150      # عدد الأحرف المتداخلة بين قطعتين متتاليتين

# فواصل الجمل: نقطة، علامة استفهام، فاصلة عربية/إنجليزية، فاصلة منقوطة عربية، وسطر جديد
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.؟?!،؛;])\s+|\n+")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """قراءة JSONL بترميز UTF-8 مع تجاهل الأسطر الفارغة."""
    if not path.exists():
        raise FileNotFoundError(f"ملف المدخلات غير موجود: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def is_valid_doc(doc: dict[str, Any]) -> bool:
    """تخطي السجلات الفارغة أو التالفة (بدون محتوى نصي أو بدون معرف)."""
    content = doc.get("content")
    return (
        isinstance(content, str)
        and bool(content.strip())
        and isinstance(doc.get("document_id"), str)
        and bool(doc["document_id"])
    )


def build_document_text(doc: dict[str, Any]) -> str:
    """دمج العنوان مع المحتوى قبل التقطيع. (لا توجد حقول جداول في السجلات الحالية)."""
    title = (doc.get("title") or "").strip()
    content = (doc.get("content") or "").strip()
    tables = doc.get("tables") or []  # دعم اختياري إن وُجدت جداول مستقبلاً
    parts = [title, content]
    for table in tables:
        if isinstance(table, str) and table.strip():
            parts.append(table.strip())
        elif isinstance(table, list):
            parts.append("\n".join(" | ".join(str(c) for c in row) for row in table))
    return "\n".join(p for p in parts if p)


def split_into_units(text: str) -> list[str]:
    """تقسيم النص إلى وحدات صغيرة (جمل/فقرات) لا يتجاوز طول كل منها CHUNK_SIZE."""
    units: list[str] = []
    for piece in SENTENCE_SPLIT_RE.split(text):
        piece = piece.strip()
        if not piece:
            continue
        # جملة أطول من الحد: نقطعها بالقوة على مسافات
        while len(piece) > CHUNK_SIZE:
            cut = piece.rfind(" ", 0, CHUNK_SIZE)
            cut = cut if cut > 0 else CHUNK_SIZE
            units.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            units.append(piece)
    return units


def chunk_text(text: str) -> list[str]:
    """تجميع الوحدات في قطع حتى CHUNK_SIZE مع تداخل يقارب OVERLAP عند حدود الجمل."""
    units = split_into_units(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        added_len = len(unit) + (1 if current else 0)
        if current and current_len + added_len > CHUNK_SIZE:
            chunks.append(" ".join(current))
            # الاحتفاظ بأخر وحدات تكفي لتغطية OVERLAP أحرف لبداية القطعة التالية
            kept: list[str] = []
            kept_len = 0
            for prev in reversed(current):
                if kept_len + len(prev) + 1 > OVERLAP:
                    break
                kept.insert(0, prev)
                kept_len += len(prev) + 1
            current = kept
            current_len = sum(len(u) for u in current) + max(len(current) - 1, 0)
            # إذا لم تعد الوحدة الجديدة تتسع مع التداخل، نُفرّغ التداخل لضمان عدم تجاوز الحد
            if current and current_len + len(unit) + 1 > CHUNK_SIZE:
                current = []
                current_len = 0

        current.append(unit)
        current_len = sum(len(u) for u in current) + max(len(current) - 1, 0)

    if current:
        chunks.append(" ".join(current))
    return chunks


MIN_CHUNK_LEN = 80  # القطع الأقصر من هذا الحد تُدمج مع جارتها داخل نفس المستند


def merge_short_chunks(pieces: list[str]) -> list[str]:
    """دمج القطع القصيرة (< MIN_CHUNK_LEN) داخل مستند واحد.

    - إذا وُجدت قطعة سابقة وبقي الطول المدمج <= CHUNK_SIZE: تُدمج معها.
    - وإلا إذا وُجدت قطعة لاحقة وبقي الطول المدمج <= CHUNK_SIZE: تُدمج معها.
    - إذا كانت القطعة الوحيدة في المستند فتُترك كما هي.
    """
    result = list(pieces)
    i = 0
    while i < len(result):
        if len(result[i]) >= MIN_CHUNK_LEN or len(result) == 1:
            i += 1
            continue
        if i > 0 and len(result[i - 1]) + 1 + len(result[i]) <= CHUNK_SIZE:
            result[i - 1] = result[i - 1] + " " + result[i]
            del result[i]
            # لا نزيد i: القطعة الحالية صارت الآن القطعة السابقة المدمجة
            i -= 1
            continue
        if i + 1 < len(result) and len(result[i]) + 1 + len(result[i + 1]) <= CHUNK_SIZE:
            result[i + 1] = result[i] + " " + result[i + 1]
            del result[i]
            continue
        i += 1
    return result


def chunk_documents(university: str, docs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """تحويل مستندات جامعة واحدة إلى قطع مع البيانات الوصفية وإرجاع إحصائياتها.

    university: المفتاح بالحروف الصغيرة (svu أو svnu).
    """
    chunks: list[dict[str, Any]] = []
    valid_docs = 0
    skipped = 0
    source_file = str(UNIVERSITY_INPUTS[university].relative_to(PROJECT_ROOT)).replace("\\", "/")

    for doc in docs:
        if not is_valid_doc(doc):
            skipped += 1
            continue
        valid_docs += 1
        pieces = merge_short_chunks(chunk_text(build_document_text(doc)))
        for idx, piece in enumerate(pieces):
            chunks.append({
                "chunk_id": f"{doc['document_id']}_c{idx:03d}",
                "doc_id": doc["document_id"],
                "text": piece,
                "title": (doc.get("title") or "").strip(),
                "university": university.upper(),
                "source_file": source_file,
                "source_url": doc.get("source_url", ""),
                "publication_date": doc.get("publication_date"),
            })

    lengths = [len(c["text"]) for c in chunks] or [0]
    stats = {
        "docs_total": len(docs),
        "docs_valid": valid_docs,
        "docs_skipped": skipped,
        "chunks": len(chunks),
        "avg_len": round(mean(lengths), 1),
        "min_len": min(lengths),
        "max_len": max(lengths),
    }
    return chunks, stats


def load_and_chunk(university: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """قراءة ملف جامعة واحدة وتقطيعه، مع التحقق من تقرير الفصل أولاً."""
    if SPLIT_REPORT.exists():
        report = json.loads(SPLIT_REPORT.read_text(encoding="utf-8"))
        if not report.get("isolation_checks", {}).get(
            "government_contains_no_national_articles" if university == "svu"
            else "national_contains_no_government_articles", False
        ):
            raise RuntimeError(f"تقرير الفصل يشير إلى تداخل في بيانات {university}; أوقف الفهرسة")
    docs = read_jsonl(UNIVERSITY_INPUTS[university])
    return chunk_documents(university, docs)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(f"إعدادات التقطيع: chunk_size={CHUNK_SIZE}, overlap={OVERLAP}")
    for uni in UNIVERSITY_INPUTS:
        _, stats = load_and_chunk(uni)
        print(f"\n=== {uni.upper()} ===")
        print(f"  عدد المستندات: {stats['docs_total']} (صالحة: {stats['docs_valid']}, متخطاة: {stats['docs_skipped']})")
        print(f"  عدد القطع: {stats['chunks']}")
        print(f"  طول القطعة - متوسط: {stats['avg_len']} | أدنى: {stats['min_len']} | أعلى: {stats['max_len']}")


if __name__ == "__main__":
    main()
