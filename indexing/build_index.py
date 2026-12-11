"""Step 3: بناء حزم الفهرس لكل جامعة (SVU و SVNU منفصلتان تماماً).

الأمر:  python -m indexing.build_index

لكل جامعة تُنشأ الملفات التالية داخل rag_index_artifacts/<uni>/:
  - chunks.json        : القطع مع البيانات الوصفية
  - embeddings.npy     : التضمينات المُطبَّعة (float32)
  - bm25_index.json    : بيانات BM25 (المفردات بعد التطبيع + IDF + الأطوال)
  - manifest.json      : النموذج والبُعد وإعدادات التقطيع وعدد القطع وتاريخ البناء
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from indexing.chunker import CHUNK_SIZE, OVERLAP, UNIVERSITY_INPUTS, load_and_chunk  # noqa: E402
from indexing.embedder import ARTIFACTS_DIR, EMBED_MODEL, embed_texts, load_model  # noqa: E402

from retrieval.text import normalize_arabic  # noqa: E402  (shared with search, so BM25 tokens match)


def tokenize(text: str) -> list[str]:
    """تقسيم النص المطبّع إلى كلمات (نفس دالة البحث بالضبط)."""
    return re.findall(r"\w+", normalize_arabic(text))


def build_bm25_payload(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """حفظ الكلمات المُقطَّعة لكل قطعة مع معاملات BM25.

    نخزّن الرموز (tokens) بدل قيم IDF الداخلية لأن إعادة بناء BM25Okapi من
    الرموز سريعة جداً لهذا الحجم، ويبقى الملف بسيطاً وقابلاً للتحقق.
    """
    tokenized = [tokenize(c["text"]) for c in chunks]
    return {
        "k1": 1.5,
        "b": 0.75,
        "epsilon": 0.25,
        "normalization": "tashkeel/tatweel removed; أإآ->ا; ى->ي; ة->ه",
        "tokenized_corpus": tokenized,
    }


def build_university(university: str, model_name: str = EMBED_MODEL) -> dict[str, Any]:
    """بناء حزمة فهرس كاملة لجامعة واحدة."""
    from indexing.embedder import save_embeddings

    print(f"\n===== بناء فهرس {university.upper()} =====")
    chunks, stats = load_and_chunk(university)
    print(f"  المستندات: {stats['docs_total']} | القطع: {stats['chunks']}")

    out_dir = ARTIFACTS_DIR / university
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) القطع
    with (out_dir / "chunks.json").open("w", encoding="utf-8") as fh:
        json.dump(chunks, fh, ensure_ascii=False, indent=2)

    # 2) التضمينات (شريط تقدم داخل embed_texts)
    texts = [c["text"] for c in chunks]
    matrix = embed_texts(texts, model_name=model_name, desc=f"تضمين {university.upper()}")
    save_embeddings(university, matrix)
    dim = int(matrix.shape[1])

    # 3) BM25
    bm25_payload = build_bm25_payload(chunks)
    with (out_dir / "bm25_index.json").open("w", encoding="utf-8") as fh:
        json.dump(bm25_payload, fh, ensure_ascii=False)

    # 4) المانيفست
    manifest = {
        "university": university.upper(),
        "model_name": model_name,
        "dim": dim,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "chunk_count": len(chunks),
        "doc_count": stats["docs_valid"],
        "build_date_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(f"  تم حفظ الحزمة في: {out_dir}")
    return manifest


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    # تحميل النموذج مرة واحدة لكلتا الجامعتين
    load_model(EMBED_MODEL)
    for uni in UNIVERSITY_INPUTS:
        build_university(uni, EMBED_MODEL)
    print("\nاكتمل بناء الحزم للجامعتين.")


if __name__ == "__main__":
    main()
