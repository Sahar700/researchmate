"""
ResearchMate - AI Literature Review Agent + PDF RAG Chat
Stack: Streamlit, Groq (open-source LLMs), FAISS (vector DB), FastEmbed (open-source embeddings)
"""

import io
import json
import re
import time
from urllib.parse import quote

import faiss
import feedparser
import numpy as np
import pandas as pd
import requests
import streamlit as st
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader

st.set_page_config(page_title="ResearchMate", page_icon="📚", layout="wide")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # open-source embedding model

# ----------------------------------------------------------------------------
# Styling: vibrant gradients, animations, responsive layout
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

@keyframes gradientShift { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
@keyframes fadeUp { from{opacity:0; transform:translateY(18px)} to{opacity:1; transform:translateY(0)} }
@keyframes floaty { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-8px)} }
@keyframes pulseGlow { 0%{box-shadow:0 0 0 0 rgba(236,72,153,.55)} 70%{box-shadow:0 0 0 10px rgba(236,72,153,0)} 100%{box-shadow:0 0 0 0 rgba(236,72,153,0)} }

.hero {
  background: linear-gradient(120deg,#7c3aed,#ec4899,#f59e0b,#06b6d4);
  background-size: 300% 300%;
  animation: gradientShift 10s ease infinite, fadeUp .8s ease both;
  border-radius: 22px; padding: clamp(1.1rem, 4vw, 2.2rem); color: #fff; margin-bottom: 1.2rem;
  box-shadow: 0 12px 32px rgba(124,58,237,.35);
}
.hero h1 { margin:0; font-size: clamp(1.6rem, 6vw, 2.5rem); font-weight:700; color:#fff; letter-spacing:-.5px; line-height:1.15; }
.hero p { margin:.5rem 0 0; font-size: clamp(.9rem, 2.8vw, 1.05rem); opacity:.95; }
.hero .logo { display:inline-block; animation: floaty 3s ease-in-out infinite; }
.chips { margin-top:1rem; display:flex; flex-wrap:wrap; gap:.5rem; }
.chips span {
  background: rgba(255,255,255,.2); backdrop-filter: blur(6px);
  border: 1px solid rgba(255,255,255,.35); border-radius: 999px;
  padding: .25rem .8rem; font-size: clamp(.68rem, 2.4vw, .8rem); font-weight:500;
}

.pill { display:inline-block; padding:.35rem .8rem; border-radius:999px; font-size:.8rem;
        font-weight:600; color:#fff; margin-bottom:.6rem; }
.pill.own { background:linear-gradient(90deg,#10b981,#06b6d4); }
.pill.builtin { background:linear-gradient(90deg,#7c3aed,#ec4899); animation: pulseGlow 2.4s infinite; }
.pill.none { background:linear-gradient(90deg,#ef4444,#f59e0b); }

.stButton > button, .stDownloadButton > button, .stLinkButton > a {
  border-radius: 12px !important; border: none !important; color: #fff !important; font-weight: 600 !important;
  background: linear-gradient(90deg,#7c3aed,#ec4899) !important;
  transition: transform .2s ease, box-shadow .2s ease, filter .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {
  transform: translateY(-2px) scale(1.02); filter: brightness(1.08);
  box-shadow: 0 8px 20px rgba(236,72,153,.4);
}
.stButton > button:disabled { filter: grayscale(.7) opacity(.6); }

.stTabs [data-baseweb="tab-list"] { gap: 6px; flex-wrap: nowrap; overflow-x: auto; scrollbar-width: thin; }
.stTabs [data-baseweb="tab"] { border-radius: 12px 12px 0 0; padding: 10px 18px; font-weight: 600; white-space: nowrap; transition: background .25s; }
.stTabs [data-baseweb="tab"]:hover { background: rgba(124,58,237,.12); }
.stTabs [aria-selected="true"] { background: linear-gradient(90deg,rgba(124,58,237,.22),rgba(236,72,153,.22)); }

[data-testid="stExpander"] { border-radius: 14px; border: 1px solid rgba(124,58,237,.35); animation: fadeUp .5s ease both; }
[data-testid="stChatMessage"] { border-radius: 16px; animation: fadeUp .4s ease both; }
[data-testid="stAlert"] { border-radius: 14px; animation: fadeUp .4s ease both; }
[data-testid="stFileUploader"] section { border: 2px dashed #ec4899; border-radius: 16px; transition: background .25s, border-color .25s; }
[data-testid="stFileUploader"] section:hover { background: rgba(236,72,153,.08); border-color: #7c3aed; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,rgba(124,58,237,.14),rgba(6,182,212,.10)); }

/* ---- Informative components ---- */
.steps { display:grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: .5rem 0 1.2rem; }
.step { border-radius:16px; padding:1rem 1.1rem; border:1px solid rgba(124,58,237,.35);
        background: linear-gradient(145deg, rgba(124,58,237,.10), rgba(236,72,153,.08));
        animation: fadeUp .6s ease both; transition: transform .25s, box-shadow .25s; }
.step:hover { transform: translateY(-4px); box-shadow: 0 10px 24px rgba(124,58,237,.25); }
.step .num { display:inline-flex; width:2rem; height:2rem; align-items:center; justify-content:center;
             border-radius:50%; font-weight:700; color:#fff; margin-bottom:.4rem;
             background: linear-gradient(135deg,#7c3aed,#ec4899); }
.step h4 { margin:.1rem 0 .3rem; font-size:1rem; }
.step p { margin:0; font-size:.88rem; opacity:.85; }
[data-testid="stMetric"] { border-radius:16px; padding:.8rem 1rem; border:1px solid rgba(124,58,237,.35);
        background: linear-gradient(145deg, rgba(124,58,237,.12), rgba(6,182,212,.08)); animation: fadeUp .5s ease both; }
[data-testid="stMetricValue"] { font-weight:700; }
.badge { display:inline-block; padding:.1rem .6rem; border-radius:999px; font-size:.72rem;
         font-weight:600; color:#fff; margin-right:.3rem; }
.badge.ss { background:#7c3aed; } .badge.ax { background:#ec4899; } .badge.yr { background:#06b6d4; }
.footer { text-align:center; opacity:.65; font-size:.8rem; margin:2rem 0 .5rem; }

/* ---- Responsive foundations (all screen sizes) ---- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] { overflow-x: hidden; max-width: 100vw; }
.block-container { max-width: 1400px !important; margin: 0 auto; }
img, video, canvas { max-width: 100%; height: auto; }
.stMarkdown, .stMarkdown p, [data-testid="stExpander"], [data-testid="stChatMessage"] {
  overflow-wrap: anywhere; word-break: break-word;
}
.mobile-hint {
  display: none; margin: 0 0 1rem; padding: .6rem .9rem; border-radius: 12px; font-size: .85rem;
  background: rgba(124,58,237,.14); border: 1px solid rgba(124,58,237,.35);
}

/* ---- Tablets and phones ---- */
@media (max-width: 992px) {
  .block-container { padding-left: 1.2rem !important; padding-right: 1.2rem !important; }
}
@media (max-width: 768px) {
  .block-container { padding: 3.2rem .9rem 2rem !important; }
  .hero { border-radius: 16px; margin-bottom: .9rem; }
  .hero .chips { gap: .4rem; }
  .mobile-hint { display: block; }
  .steps { grid-template-columns: 1fr; }
  .stButton > button, .stDownloadButton > button, .stLinkButton > a { width: 100%; }
  .stTabs [data-baseweb="tab"] { padding: 8px 12px; font-size: .85rem; }
  [data-testid="stChatMessage"] { padding: .6rem .5rem; }
  [data-testid="stFileUploader"] section { padding: .8rem; }
}
@media (max-width: 480px) {
  .block-container { padding: 3rem .6rem 1.5rem !important; }
  .chips span { padding: .2rem .6rem; }
  .stTabs [data-baseweb="tab"] { padding: 7px 9px; font-size: .8rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Sidebar settings
# ----------------------------------------------------------------------------
def default_key():
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return ""


with st.sidebar:
    st.header("⚙️ Settings")
    user_key = st.text_input(
        "Your Groq API key (optional)", type="password",
        help="Leave empty to use the app's built-in key. If it stops working or hits its "
             "limit, paste your own free key from console.groq.com")
    api_key = user_key.strip() or default_key()
    if user_key.strip():
        st.markdown('<span class="pill own">🟢 Using your own key</span>', unsafe_allow_html=True)
    elif api_key:
        st.markdown('<span class="pill builtin">🟣 Using built-in key</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill none">🔴 No API key found</span>', unsafe_allow_html=True)
    model = st.text_input("Model name", value="openai/gpt-oss-120b",
                          help="Any model ID from console.groq.com/docs/models, e.g. "
                               "openai/gpt-oss-20b (smaller and faster).")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    st.divider()
    st.subheader("Literature search")
    per_source = st.slider("Papers per source", 3, 15, 6,
                           help="Keep low on Groq's free tier to avoid rate limits.")
    st.subheader("PDF RAG")
    chunk_size = st.slider("Chunk size (words)", 100, 500, 250, 25)
    chunk_overlap = st.slider("Chunk overlap (words)", 0, 100, 40, 10)
    top_k = st.slider("Chunks retrieved (top-k)", 1, 10, 4)
    st.divider()
    if st.button("🧹 Clear all results", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    st.caption("Tip: openai/gpt-oss-20b is faster and uses fewer tokens than the 120b model.")


# ----------------------------------------------------------------------------
# LLM helpers (Groq)
# ----------------------------------------------------------------------------
def llm(system, user, json_mode=False, history=None):
    client = Groq(api_key=api_key)
    messages = [{"role": "system", "content": system}]
    messages += history or []
    messages.append({"role": "user", "content": user})
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    try:
        resp = client.chat.completions.create(
            model=model.strip(), messages=messages, temperature=temperature, **kwargs
        )
    except Exception as e:
        # Some models reject JSON mode; retry as plain text (safe_json still parses it).
        if json_mode and "response_format" in str(e).lower():
            resp = client.chat.completions.create(
                model=model.strip(), messages=messages, temperature=temperature
            )
        else:
            raise
    return resp.choices[0].message.content


def show_error(e):
    """Show the error plus a hint that tells the user to enter their own key if needed."""
    st.error(f"Something went wrong: {e}")
    low = str(e).lower()
    if "model_not_found" in low or "does not exist" in low:
        st.warning("🤖 This model isn't available on your Groq account. Change **Model name** "
                   "in the sidebar to `openai/gpt-oss-120b` (or `openai/gpt-oss-20b`). "
                   "Full list: console.groq.com/docs/models")
    elif any(x in low for x in ("401", "403", "invalid api key", "authentication", "api key")):
        st.warning("🔑 The API key was rejected. Paste your own free Groq key in the sidebar "
                   "(get one at console.groq.com).")
    elif any(x in low for x in ("429", "rate limit", "quota")):
        st.warning("⏳ Rate limit reached. Wait a minute, lower 'Papers per source', switch to "
                   "openai/gpt-oss-20b, or enter your own Groq key in the sidebar.")


def safe_json(text):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {"summaries": {}, "themes": []}


# ----------------------------------------------------------------------------
# Paper search (Semantic Scholar + arXiv)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=3600)
def search_semantic_scholar(q, limit):
    headers = {}
    try:
        s2_key = st.secrets.get("SEMANTIC_SCHOLAR_API_KEY", "")
    except Exception:
        s2_key = ""
    if s2_key:
        headers["x-api-key"] = s2_key
    for attempt in range(3):  # retry with backoff on 429 (rate limit)
        r = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": q, "limit": limit,
                    "fields": "title,abstract,year,authors,venue,externalIds,url"},
            headers=headers, timeout=25,
        )
        if r.status_code == 429 and attempt < 2:
            time.sleep(2 * (attempt + 1))
            continue
        break
    r.raise_for_status()
    out = []
    for p in r.json().get("data", []):
        if not p.get("abstract"):
            continue
        out.append({
            "title": p["title"], "abstract": p["abstract"], "year": p.get("year") or "n.d.",
            "authors": [a["name"] for a in p.get("authors", [])],
            "venue": p.get("venue") or "Semantic Scholar",
            "doi": (p.get("externalIds") or {}).get("DOI"),
            "url": p.get("url"), "source": "Semantic Scholar",
        })
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def search_arxiv(q, limit):
    terms = " AND ".join(f"all:{w}" for w in q.split())
    feed = feedparser.parse(
        f"http://export.arxiv.org/api/query?search_query={quote(terms, safe=':')}&max_results={limit}"
    )
    return [{
        "title": " ".join(e.title.split()), "abstract": " ".join(e.summary.split()),
        "year": int(e.published[:4]), "authors": [a.name for a in e.authors],
        "venue": "arXiv", "doi": None, "url": e.link, "source": "arXiv",
    } for e in feed.entries]


def norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def get_papers(q, limit):
    papers, seen = [], set()
    for name, fn in (("Semantic Scholar", search_semantic_scholar), ("arXiv", search_arxiv)):
        try:
            for p in fn(q, limit):
                if norm(p["title"]) not in seen:
                    seen.add(norm(p["title"]))
                    papers.append(p)
        except Exception as e:
            st.warning(f"{name} is busy or unavailable right now, so results come from the "
                       "other source. Try again in a minute for more papers.")
    return papers


# ----------------------------------------------------------------------------
# Literature review pipeline
# ----------------------------------------------------------------------------
def numbered(papers):
    return "\n\n".join(
        f"[{i}] {p['title']} ({p['year']}) by {', '.join(p['authors'][:3])}\n{p['abstract'][:700]}"
        for i, p in enumerate(papers, 1)
    )


def summarize_and_theme(topic, papers):
    system = (
        "You are a research assistant. Use ONLY the provided papers. Return valid JSON: "
        '{"summaries": {"1": "two-sentence summary", ...}, '
        '"themes": [{"name": "...", "paper_ids": [1,2], "description": "..."}]}'
    )
    return safe_json(llm(system, f"Topic: {topic}\n\nPapers:\n{numbered(papers)}", json_mode=True))


def find_gaps(topic, papers, themes):
    system = (
        "Identify 4-5 research gaps: under-studied areas, conflicting results, weak methods, "
        "missing populations. Reference papers as [n]. Use ONLY the provided papers."
    )
    return llm(system, f"Topic: {topic}\nThemes: {json.dumps(themes)}\n\nPapers:\n{numbered(papers)}")


def draft_review(topic, papers, themes, gaps):
    system = (
        "Write an academic literature review (introduction, one section per theme, research gaps, "
        "conclusion). STRICT RULES: cite ONLY with bracket numbers like [3] or [2,5] matching the "
        "provided list. Never invent papers, authors, or statistics not in the list. "
        "Do not write a reference list."
    )
    return llm(system, f"Topic: {topic}\nThemes: {json.dumps(themes)}\nGaps:\n{gaps}\n\nPapers:\n{numbered(papers)}")


# ----------------------------------------------------------------------------
# Citation checker + exports
# ----------------------------------------------------------------------------
def check_citations(text, papers):
    cited = {int(n) for grp in re.findall(r"\[([\d,\s]+)\]", text)
             for n in grp.split(",") if n.strip().isdigit()}
    valid = set(range(1, len(papers) + 1))
    return {"fake": sorted(cited - valid), "verified": sorted(cited & valid),
            "unused": sorted(valid - cited)}


def strip_fake(text, fake):
    for n in fake:
        text = re.sub(rf"\[{n}\]", "[citation removed]", text)
    return text


def to_bibtex(papers):
    entries = []
    for i, p in enumerate(papers, 1):
        last = re.sub(r"[^a-z]", "", p["authors"][0].split()[-1].lower()) if p["authors"] else "anon"
        entries.append(
            f"@article{{{last}{p['year']}_{i},\n  title={{{p['title']}}},\n"
            f"  author={{{' and '.join(p['authors'])}}},\n  year={{{p['year']}}},\n"
            f"  journal={{{p['venue']}}},\n  doi={{{p.get('doi') or ''}}}\n}}"
        )
    return "\n\n".join(entries)


def apa_name(n):
    parts = n.split()
    if len(parts) < 2:
        return n
    return f"{parts[-1]}, {'. '.join(x[0] for x in parts[:-1])}."


def to_apa(papers):
    lines = []
    for p in sorted(papers, key=lambda x: (x["authors"] or ["zzz"])[0].split()[-1]):
        au = ", ".join(apa_name(a) for a in p["authors"][:6]) or "Anonymous"
        link = f"https://doi.org/{p['doi']}" if p.get("doi") else p["url"]
        lines.append(f"{au} ({p['year']}). {p['title']}. {p['venue']}. {link}")
    return "\n\n".join(lines)


# ----------------------------------------------------------------------------
# PDF RAG (FAISS + FastEmbed)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model (first run only)...")
def get_embedder():
    return TextEmbedding(EMBED_MODEL)


def embed(texts):
    vecs = np.array(list(get_embedder().embed(texts)), dtype="float32")
    faiss.normalize_L2(vecs)
    return vecs


def chunk_text(text, size, overlap):
    words = text.split()
    step = max(size - overlap, 1)
    chunks = []
    for i in range(0, len(words), step):
        c = " ".join(words[i:i + size])
        if c:
            chunks.append(c)
        if i + size >= len(words):
            break
    return chunks


def build_store(files, size, overlap):
    chunks, meta, n_pages = [], [], 0
    for f in files:
        reader = PdfReader(io.BytesIO(f.getvalue()))
        n_pages += len(reader.pages)
        for pno, page in enumerate(reader.pages, 1):
            for c in chunk_text(page.extract_text() or "", size, overlap):
                chunks.append(c)
                meta.append({"file": f.name, "page": pno})
    if not chunks:
        return None
    vecs = embed(chunks)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return {"index": index, "chunks": chunks, "meta": meta,
            "pages": n_pages, "files": len(files)}


def retrieve(store, question, k):
    scores, ids = store["index"].search(embed([question]), min(k, len(store["chunks"])))
    return [(store["chunks"][i], store["meta"][i], float(s))
            for s, i in zip(scores[0], ids[0]) if i >= 0]


def rag_answer(store, question, history):
    hits = retrieve(store, question, top_k)
    context = "\n\n".join(f"[{m['file']} p.{m['page']}]\n{c}" for c, m, _ in hits)
    system = (
        "Answer the question using ONLY the context below. Cite sources as [file p.X]. "
        "If the answer is not in the context, say you could not find it in the documents.\n\n"
        f"CONTEXT:\n{context}"
    )
    return llm(system, question, history=history[-6:]), hits


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1><span class="logo">📚</span> ResearchMate</h1>
      <p>Weeks of reading, summarized in an hour, with real citations.</p>
      <div class="chips">
        <span>🔎 Paper search agent</span><span>🧠 Theme &amp; gap finder</span>
        <span>✅ Citation checker</span><span>📄 PDF RAG chat</span><span>⚡ Powered by Groq</span>
      </div>
    </div>
    <div class="mobile-hint">📱 Tap the <b>&raquo;</b> arrow at the top-left to open Settings (API key &amp; model).</div>
    """,
    unsafe_allow_html=True,
)

if not api_key:
    st.info("👈 No built-in API key found. Enter your Groq API key in the sidebar to begin.")

STEPS_HTML = """
<div class="steps">
  <div class="step"><div class="num">1</div><h4>Enter a topic</h4>
    <p>Type any research area. Specific topics return better papers.</p></div>
  <div class="step"><div class="num">2</div><h4>The agent does the reading</h4>
    <p>It searches Semantic Scholar and arXiv, summarizes each paper and groups them by theme.</p></div>
  <div class="step"><div class="num">3</div><h4>Get a verified review</h4>
    <p>Receive research gaps and a cited draft. Every citation is checked against real papers.</p></div>
</div>
"""
EXAMPLES = ["LLM agents in healthcare", "Deepfake detection methods", "Federated learning privacy"]
QUICK_QUESTIONS = ["Summarize this document", "What are the key findings?", "List the main conclusions"]


def set_topic(t):
    st.session_state["topic"] = t


tab_review, tab_rag = st.tabs(["🔎 Literature Review Agent", "📄 Chat with your PDFs"])

# ---------------- Tab 1: Literature review ----------------
with tab_review:
    if "lit" not in st.session_state:
        st.markdown(STEPS_HTML, unsafe_allow_html=True)
    topic = st.text_input(
        "Research topic", key="topic", placeholder="e.g. LLM agents for healthcare diagnosis",
        help="Be specific: 'deep learning for skin cancer detection' works better than 'AI in medicine'.")
    st.caption("💡 Try an example:")
    for col, ex in zip(st.columns(3), EXAMPLES):
        col.button(ex, key=f"ex_{ex}", use_container_width=True, on_click=set_topic, args=(ex,))
    if st.button("🚀 Run literature review", type="primary", disabled=not (api_key and topic.strip())):
        try:
            with st.status("Working...", expanded=True) as status:
                st.write("🔎 Searching Semantic Scholar and arXiv...")
                papers = get_papers(topic, per_source)
                if not papers:
                    st.error("No papers found. Try a broader topic.")
                    st.stop()
                st.write(f"Found {len(papers)} papers. 🧠 Summarizing and grouping by theme...")
                data = summarize_and_theme(topic, papers)
                st.write("🕳️ Finding research gaps...")
                gaps = find_gaps(topic, papers, data.get("themes", []))
                st.write("✍️ Drafting literature review...")
                review = draft_review(topic, papers, data.get("themes", []), gaps)
                check = check_citations(review, papers)
                review = strip_fake(review, check["fake"])
                status.update(label="Done!", state="complete")
            st.session_state["lit"] = dict(topic=topic, papers=papers, data=data, gaps=gaps,
                                           review=review, check=check)
            st.toast("Your literature review is ready! 🎉", icon="✅")
        except Exception as e:
            show_error(e)

    if "lit" in st.session_state:
        s = st.session_state["lit"]
        n_papers = len(s["papers"])
        years = [p["year"] for p in s["papers"] if isinstance(p["year"], int)]
        st.subheader(f"Results for: {s.get('topic', '')}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("📄 Papers", n_papers)
        m2.metric("🧩 Themes", len(s["data"].get("themes", [])))
        m3.metric("✅ Verified citations", len(s["check"]["verified"]))
        m4.metric("📅 Years", f"{min(years)}–{max(years)}" if years else "n/a")
        t1, t2, t3, t4, t5 = st.tabs(["📄 Papers", "🧩 Themes", "🕳️ Research Gaps", "✍️ Review", "⬇️ Export"])
        with t1:
            if years:
                st.caption("Papers by publication year")
                st.bar_chart(pd.Series(years).value_counts().sort_index(), color="#ec4899")
            sort_by = st.selectbox("Sort papers", ["Search order", "Newest first", "Oldest first"])
            order = list(enumerate(s["papers"], 1))
            if sort_by == "Newest first":
                order.sort(key=lambda t: t[1]["year"] if isinstance(t[1]["year"], int) else 0, reverse=True)
            elif sort_by == "Oldest first":
                order.sort(key=lambda t: t[1]["year"] if isinstance(t[1]["year"], int) else 9999)
            st.caption("Numbers in [brackets] match the citations in the review. "
                       "Summaries are based on abstracts, not full papers.")
            for i, p in order:
                badge = "ss" if p["source"] == "Semantic Scholar" else "ax"
                with st.expander(f"[{i}] {p['title']} ({p['year']})"):
                    st.markdown(f'<span class="badge {badge}">{p["source"]}</span>'
                                f'<span class="badge yr">{p["year"]}</span>', unsafe_allow_html=True)
                    st.write(s["data"].get("summaries", {}).get(str(i), p["abstract"][:400] + "..."))
                    st.caption(f"👥 {', '.join(p['authors'][:4]) or 'Unknown authors'}")
                    st.link_button("Open paper ↗", p["url"])
        with t2:
            themes = s["data"].get("themes", [])
            if not themes:
                st.info("No themes were returned. Run again or try a different model.")
            for th in themes:
                with st.container(border=True):
                    st.markdown(f"#### 🧩 {th.get('name', 'Theme')}")
                    st.write(th.get("description", ""))
                    ids = [int(i) for i in th.get("paper_ids", [])
                           if str(i).isdigit() and 1 <= int(i) <= n_papers]
                    for i in ids:
                        st.markdown(f"- **[{i}]** {s['papers'][i - 1]['title']}")
        with t3:
            st.markdown(s["gaps"])
        with t4:
            c = s["check"]
            st.success(f"✅ {len(c['verified'])} citations verified against retrieved papers")
            if c["fake"]:
                st.warning(f"🚫 Removed {len(c['fake'])} fabricated citations: {c['fake']}")
            else:
                st.caption("No fabricated citations detected.")
            if c["unused"]:
                st.caption(f"ℹ️ Papers not cited in this draft: {c['unused']}")
            st.markdown(s["review"])
            st.caption("⚠️ AI-generated draft. Check it against the papers before submitting it as your own work.")
        with t5:
            st.caption("References are built from the databases' own metadata, never written by the AI.")
            st.download_button("⬇️ BibTeX (.bib)", to_bibtex(s["papers"]), "references.bib",
                               use_container_width=True)
            st.download_button("⬇️ APA references (.txt)", to_apa(s["papers"]), "references.txt",
                               use_container_width=True)
            st.download_button("⬇️ Review (.md)", s["review"], "review.md", use_container_width=True)

# ---------------- Tab 2: PDF RAG ----------------
with tab_rag:
    files = st.file_uploader("Upload one or more PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Process PDFs", disabled=not files):
        with st.spinner("Extracting text, chunking, embedding, building FAISS index..."):
            store = build_store(files, chunk_size, chunk_overlap)
        if store is None:
            st.error("No extractable text found (scanned PDFs need OCR).")
        else:
            st.session_state["store"] = store
            st.session_state["chat"] = []
            st.success(f"Indexed {len(store['chunks'])} chunks from {len(files)} file(s).")

    if "store" in st.session_state:
        stt = st.session_state["store"]
        sa, sb, sc = st.columns(3)
        sa.metric("📁 Files", stt.get("files", 0))
        sb.metric("📃 Pages", stt.get("pages", 0))
        sc.metric("🧱 Chunks", len(stt["chunks"]))
        st.caption("💡 Try a quick question:")
        for col, qq in zip(st.columns(3), QUICK_QUESTIONS):
            if col.button(qq, key=f"q_{qq}", use_container_width=True):
                st.session_state["pending_q"] = qq
        for msg in st.session_state["chat"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        question = st.chat_input("Ask a question about your PDFs") or st.session_state.pop("pending_q", None)
        if question:
            if not api_key:
                st.warning("Add your Groq API key in the sidebar first.")
            else:
                with st.chat_message("user"):
                    st.markdown(question)
                try:
                    answer, hits = rag_answer(st.session_state["store"], question,
                                              st.session_state["chat"])
                    with st.chat_message("assistant"):
                        st.markdown(answer)
                        with st.expander("Sources used"):
                            for c, m, score in hits:
                                st.caption(f"{m['file']} · page {m['page']} · score {score:.2f}")
                                st.write(c[:400] + "...")
                    st.session_state["chat"] += [{"role": "user", "content": question},
                                                 {"role": "assistant", "content": answer}]
                except Exception as e:
                    show_error(e)
        if st.session_state["chat"]:
            ca, cb = st.columns(2)
            transcript = "\n\n".join(f"**{m['role'].title()}:** {m['content']}"
                                     for m in st.session_state["chat"])
            ca.download_button("⬇️ Download chat", transcript, "chat.md", use_container_width=True)
            if cb.button("🗑️ Clear chat", use_container_width=True):
                st.session_state["chat"] = []
                st.rerun()
    else:
        st.info("📥 Upload PDFs above, then click **Process PDFs**. Text-based PDFs work best. "
                "The first run downloads the embedding model, so it can take a minute.")

with st.expander("ℹ️ How it works, tips and limits"):
    st.markdown(
        """
**Literature Review Agent**
- Searches Semantic Scholar and arXiv, then removes duplicate papers.
- The AI reads each paper's *abstract* (not the full text), groups papers into themes, and finds gaps.
- The AI only cites papers by number. A checker removes any number that doesn't match a real paper, and the reference list comes from the databases' metadata.

**Chat with your PDFs**
- Your PDFs are split into overlapping chunks, turned into embeddings, and stored in a FAISS vector index.
- Each question retrieves the most similar chunks, and the AI answers using only those, with page citations.

**Tips**
- Specific topics give better results. If you hit a rate limit, reduce *Papers per source*, wait a minute, or add your own Groq key in the sidebar.
- Scanned PDFs have no text layer and need OCR first.
- Always review AI drafts before using them in your own work.
        """
    )
st.markdown(
    '<div class="footer">Built with Streamlit · Groq · FAISS · FastEmbed</div>',
    unsafe_allow_html=True,
)
