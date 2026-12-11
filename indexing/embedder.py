"""Step 2: توليد التضمينات (embeddings) للقطع لكل جامعة على حدة.

النموذج الافتراضي paraphrase-multilingual-MiniLM-L12-v2 (خفيف ومتعدد اللغات).
يمكن تغييره عبر متغير البيئة EMBED_MODEL.
المخرجات: embeddings.npy بصيغة float32 ومُطبَّعة (normalized) لكل جامعة.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm
from indexing.device import resolve_device

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# النموذج الافتراضي، ويُقرأ من متغير البيئة EMBED_MODEL إن وُجد
EMBED_MODEL = os.environ.get(
    "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", "16"))  # قابل للزيادة عند توفر ذاكرة GPU كافية

ARTIFACTS_DIR = PROJECT_ROOT / "rag_index_artifacts"

_model_cache: dict[tuple[str, str], Any] = {}


def load_model(model_name: str = EMBED_MODEL):
    """تحميل نموذج SentenceTransformer مرة واحدة فقط وإعادة استخدامه."""
    device = resolve_device()
    cache_key = (model_name, device)
    if cache_key not in _model_cache:
        # استيراد متأخر حتى لا يُحمّل torch عند استيراد الوحدة فقط
        from sentence_transformers import SentenceTransformer

        print(f"تحميل نموذج التضمين: {model_name} على {device}")
        _model_cache[cache_key] = SentenceTransformer(model_name, device=device)
    return _model_cache[cache_key]


def embed_texts(texts: list[str], model_name: str = EMBED_MODEL, desc: str = "Embedding") -> np.ndarray:
    """تضمين قائمة نصوص دفعة دفعة مع شريط تقدم، وإرجاع مصفوفة float32 مُطبَّعة."""
    model = load_model(model_name)
    vectors: list[np.ndarray] = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc=desc, unit="batch"):
        batch = texts[start:start + BATCH_SIZE]
        emb = model.encode(
            batch,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,  # تطبيع L2 حتى يصبح الضرب الداخلي = التشابه الجيبي
            show_progress_bar=False,
        )
        vectors.append(np.asarray(emb, dtype=np.float32))
    if not vectors:
        dim = model.get_sentence_embedding_dimension()
        return np.zeros((0, dim), dtype=np.float32)
    return np.vstack(vectors).astype(np.float32)


def save_embeddings(university: str, matrix: np.ndarray, out_dir: Path | None = None) -> Path:
    """حفظ مصفوفة التضمينات في rag_index_artifacts/<uni>/embeddings.npy."""
    target_dir = out_dir or (ARTIFACTS_DIR / university)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "embeddings.npy"
    np.save(path, matrix.astype(np.float32))
    return path
