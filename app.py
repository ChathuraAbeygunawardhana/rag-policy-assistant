import hashlib
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import rag

load_dotenv()

st.set_page_config(page_title="DocChat RAG", page_icon="📄", layout="wide")
st.title("📄 DocChat: Ask Your Documents")
st.caption(
    "Retrieval-Augmented Generation: Gemini embeddings, cosine-similarity search, "
    "and cited answers from a Groq-hosted LLM."
)


def read_sample_files():
    folder = Path(__file__).parent / "sample_docs"
    return [
        (p.name, p.read_bytes())
        for p in sorted(folder.glob("*"))
        if p.suffix in {".md", ".txt", ".pdf"}
    ]


def render_sources(hits, min_score):
    with st.expander(f"Retrieved passages ({len(hits)})"):
        for h in hits:
            flag = "" if h.score >= min_score else " (below threshold)"
            st.markdown(
                f"**[{h.rank}] {h.chunk.source}, p.{h.chunk.page}** · similarity `{h.score:.2f}`{flag}"
            )
            st.caption(h.chunk.text)


def render_document_viewer(files):
    """Let people read the indexed document(s) on screen, so they know what to ask about."""
    label = "📖 View document" + ("s" if len(files) > 1 else "")
    with st.expander(label):
        names = [n for n, _ in files]
        name = (
            names[0]
            if len(names) == 1
            else st.selectbox("Choose a document", names, key="viewer_doc")
        )
        data = dict(files)[name]
        st.caption(name)
        if name.lower().endswith(".pdf"):
            for page_no, text in rag.load_pages(name, data):
                st.markdown(f"**Page {page_no}**")
                st.text(text or "(no extractable text on this page)")
        elif name.lower().endswith(".md"):
            st.markdown(data.decode("utf-8", errors="ignore"))
        else:
            st.text(data.decode("utf-8", errors="ignore"))
        st.download_button("Download this file", data, file_name=name)


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload PDF, TXT or MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    st.header("Retrieval settings")
    top_k = st.slider("Passages to retrieve (top-k)", 1, 8, 4)
    min_score = st.slider(
        "Min similarity to answer",
        0.0,
        0.9,
        0.35,
        0.05,
        help="If the best match scores below this, the app says it can't find an answer "
        "instead of letting the LLM guess.",
    )

files = [(u.name, u.getvalue()) for u in uploads] if uploads else read_sample_files()
if not uploads:
    st.info(
        "No upload yet: using the built-in sample (a fictional remote-work policy). "
        "Open **View document** below to read it, then try: *How much is the home office stipend?* "
        "or *Who approves a 350 USD expense?*"
    )

# ---------------- Build index (only when files change) ----------------
signature = tuple((n, hashlib.md5(b).hexdigest()) for n, b in files)
if st.session_state.get("signature") != signature:
    try:
        with st.spinner("Chunking and embedding documents..."):
            st.session_state.index = rag.build_index(files)
    except Exception as e:
        st.error(f"Could not embed the documents: {e}")
        st.stop()
    st.session_state.signature = signature
    st.session_state.messages = []

index = st.session_state.index
if not index.chunks:
    st.error(
        "No extractable text found. Scanned PDFs need OCR, which this demo doesn't include."
    )
    st.stop()
st.sidebar.success(f"Indexed {len(index.chunks)} chunks from {len(files)} file(s)")
if index.truncated:
    st.sidebar.warning(
        f"Large upload: only the first {rag.MAX_CHUNKS} chunks were indexed "
        "to stay within free-tier API limits."
    )
st.sidebar.caption(
    "Privacy note: document text is sent to Google (embeddings) and Groq (answers)."
)

render_document_viewer(files)

# ---------------- Chat ----------------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("hits"):
            render_sources(m["hits"], min_score)

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        hits = rag.retrieve(index, question, top_k)
    except Exception as e:
        hits = []
        st.error(f"Retrieval failed: {e}")
    relevant = [h for h in hits if h.score >= min_score]

    with st.chat_message("assistant"):
        if not relevant:
            answer = (
                "I couldn't find anything relevant to that in the documents."
                if hits
                else "Retrieval failed, so I can't answer right now."
            )
            st.markdown(answer)
        else:
            try:
                answer = st.write_stream(rag.stream_answer(question, relevant))
            except Exception as e:
                answer = f"Generation failed: {e}"
                st.error(answer)
        if hits:
            render_sources(hits, min_score)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "hits": hits}
    )
