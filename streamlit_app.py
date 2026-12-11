"""Streamlit front end for the University Achievements RAG (no separate API needed)."""
import asyncio
import html
import json
import os
from pathlib import Path

import streamlit as st

# Streamlit Cloud keeps keys in "Secrets"; expose them as environment variables.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass  # running locally: the key comes from .env
os.environ.setdefault("RERANKER_ENABLED", "false")  # keeps memory low on free hosting
os.environ.setdefault("RAG_DEVICE", "cpu")

from api import _generate_answer, _make_context, _retrieve, _select_universities  # noqa: E402
from retrieval.search import warmup  # noqa: E402

st.set_page_config(page_title="منصة إنجازات الجامعات", page_icon="🎓", layout="centered")
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Readex+Pro:wght@300;400;600;700&display=swap');
html, body, .stApp, button, input, textarea, select { font-family: 'Readex Pro', sans-serif !important; }
.stApp { direction: rtl; background: radial-gradient(60vw 50vh at 85% -5%, rgba(47,224,200,.28), transparent 70%),
  radial-gradient(50vw 45vh at 5% 10%, rgba(74,163,255,.24), transparent 70%), #06141b; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 900px; padding-top: 2.5rem; }
.badge { display: inline-flex; gap: 8px; align-items: center; padding: 5px 14px; border: 1px solid rgba(255,255,255,.14);
  border-radius: 99px; background: rgba(255,255,255,.05); font-size: .85rem; color: #8fb0b6; }
.badge i { width: 9px; height: 9px; border-radius: 50%; background: #2fe0c8; box-shadow: 0 0 12px #2fe0c8; }
.hero { text-align: center; padding: 1rem 0 1.6rem; }
.hero h1 { font-size: clamp(2rem, 6vw, 3.6rem); font-weight: 700; line-height: 1.3; margin: .8rem 0; padding: 0;
  background: linear-gradient(100deg, #eaf6f6 25%, #2fe0c8 62%, #f5c76a); -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { color: #8fb0b6; font-weight: 300; max-width: 520px; margin: auto; }
.stats { display: flex; justify-content: center; gap: clamp(20px, 6vw, 56px); margin-top: 1.4rem; }
.stats b { display: block; font-size: 2rem; font-weight: 600; line-height: 1.3; }
.stats span { color: #8fb0b6; font-size: .85rem; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; padding: 4px; border: 1px solid rgba(255,255,255,.12); border-radius: 99px;
  background: rgba(255,255,255,.05); width: fit-content; margin: 0 auto 1rem; }
.stTabs [data-baseweb="tab"] { border-radius: 99px; padding: 6px 24px; height: auto; }
.stTabs [aria-selected="true"] { background: #eaf6f6; color: #06141b !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stButton button { border-radius: 99px; border: 1px solid rgba(255,255,255,.14); background: rgba(255,255,255,.05); color: #8fb0b6; font-size: .85rem; }
.stButton button:hover { border-color: #2fe0c8; color: #eaf6f6; }
[data-testid="stChatInput"] { border-radius: 18px; border: 1px solid rgba(47,224,200,.55); box-shadow: 0 12px 50px -18px #2fe0c8; }
[data-testid="stChatMessage"] { background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.12); border-radius: 18px; padding: 1rem 1.2rem; }
.card { padding: 18px 20px; margin-bottom: 14px; border-radius: 20px; background: rgba(255,255,255,.055); border: 1px solid rgba(255,255,255,.12); transition: .25s; }
.card:hover { transform: translateY(-3px); border-color: #2fe0c8; }
.card a { color: #eaf6f6; font-weight: 600; text-decoration: none; line-height: 1.9; }
.card a:hover { color: #2fe0c8; }
.card .meta { color: #8fb0b6; font-size: .8rem; margin-bottom: 4px; }
.tag { display: inline-block; margin-inline-end: 10px; padding: 1px 12px; border-radius: 99px; font-size: .78rem; color: #f5c76a; border: 1px solid rgba(245,199,106,.45); }
</style>
""",
    unsafe_allow_html=True,
)

NAMES = {"SVU": "جنوب الوادي", "SVNU": "الأهلية"}
UNI_OPTIONS = {"تحديد تلقائي": "auto", "جنوب الوادي": "svu", "الأهلية": "svnu"}


@st.cache_resource(show_spinner="جاري تحميل الفهارس والموديل…")
def load_indexes() -> bool:
    warmup()
    return True


@st.cache_data(ttl=3600, show_spinner=False)
def answer(question: str, university: str):
    unis = _select_universities(question, university)
    results = _retrieve(question, unis, 30, 5)
    context = _make_context(results)
    if not context:
        return "لم أجد معلومات كافية للإجابة عن السؤال.", []
    text = asyncio.run(_generate_answer(question, context))
    sources, seen = [], set()
    for item in results:
        url = item.get("source_url") or item.get("url")
        key = url or item.get("title")
        if key in seen:
            continue
        seen.add(key)
        sources.append((item.get("title") or "بدون عنوان", url, item.get("publication_date") or item.get("date") or ""))
    return text, sources


@st.cache_data
def load_news():
    path = Path(__file__).parent / "frontend" / "news.json"
    return json.loads(path.read_text(encoding="utf-8"))


_news = load_news()
st.markdown(
    f"""
<div class="hero">
  <span class="badge"><i></i>مدعوم بالذكاء الاصطناعي</span>
  <h1>اسأل عن إنجازات جامعتك</h1>
  <p>مساعد ذكي بيجاوب من أخبار جامعة جنوب الوادي والجامعة الأهلية الرسمية، ومعاه مصدر كل إجابة.</p>
  <div class="stats">
    <div><b>{len(_news)}</b><span>خبر</span></div>
    <div><b>{sum(n["u"] == "SVU" for n in _news)}</b><span>جنوب الوادي</span></div>
    <div><b>{sum(n["u"] == "SVNU" for n in _news)}</b><span>الأهلية</span></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

tab_ask, tab_news = st.tabs(["اسأل", "آخر الأخبار"])

with tab_ask:
    load_indexes()
    uni_label = st.selectbox("الجامعة", list(UNI_OPTIONS))
    suggestions = ["إيه أحدث إنجازات الجامعة؟", "هل في مسابقات فاز فيها طلاب؟", "أخبار البحث العلمي والنشر الدولي"]
    cols = st.columns(len(suggestions))
    picked = next((s for c, s in zip(cols, suggestions) if c.button(s, use_container_width=True)), None)
    question = st.chat_input("اكتب سؤالك هنا…") or picked
    if question:
        st.chat_message("user").write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("بدور في الأخبار…"):
                    text, sources = answer(question.strip(), UNI_OPTIONS[uni_label])
                st.markdown(text)
                if sources:
                    st.caption("المصادر")
                    for title, url, date in sources:
                        st.markdown(f"- [{title}]({url}) {date}" if url else f"- {title} {date}")
            except Exception as exc:
                st.error(f"حصل خطأ: {getattr(exc, 'detail', exc)}")

with tab_news:
    news = load_news()
    c1, c2 = st.columns([2, 1])
    term = c1.text_input("ابحث في الأخبار")
    which = c2.selectbox("الجامعة ", ["الكل", "جنوب الوادي", "الأهلية"])
    code = {"جنوب الوادي": "SVU", "الأهلية": "SVNU"}.get(which)
    rows = [n for n in news if (not code or n["u"] == code) and (not term or term in n["t"] or term in n.get("x", ""))]
    st.caption(f"{len(rows)} خبر")
    for n in rows[:30]:
        st.markdown(
            f'<div class="card"><div class="meta"><span class="tag">{NAMES.get(n["u"], n["u"])}</span>{html.escape(n.get("d", ""))}</div>'
            f'<a href="{html.escape(n["l"])}" target="_blank" rel="noopener">{html.escape(n["t"])}</a></div>',
            unsafe_allow_html=True,
        )
