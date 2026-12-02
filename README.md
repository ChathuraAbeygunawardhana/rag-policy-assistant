# DocChat: Ask Your Documents (RAG)

**Live demo:** <your-streamlit-url>

Upload PDFs, TXT or Markdown files and ask questions. Answers are grounded in your documents, cite their sources, and the app refuses to answer when nothing relevant is found.

## How it works
1. **Load and chunk:** PDFs are read page by page, then split into overlapping 150-word chunks (page numbers are kept for citations).
2. **Embed:** chunks are embedded with Google's `gemini-embedding-001` through a simple API call (768 dimensions, batched, with retry on rate limits). No local model download.
3. **Retrieve:** the question is embedded the same way and compared by cosine similarity (NumPy) to get the top-k chunks.
4. **Guardrail:** if the best match is below a similarity threshold, the app answers "not found" without calling the LLM.
5. **Generate:** the remaining chunks go to a Groq-hosted LLM with a prompt that forces `[n]` citations and forbids outside knowledge. Tokens stream into the UI.
6. **Transparency:** every answer has an expander with the retrieved passages and their similarity scores.

## Run locally (virtual environment)
Requires Python 3.10+ and two free API keys:
- **Groq** (answers): console.groq.com
- **Gemini** (embeddings): aistudio.google.com

**One command (creates `venv`, installs dependencies, launches the app):**
```bash
bash run.sh       # Linux/macOS (or chmod +x run.sh && ./run.sh)
run.bat           # Windows (double-click or run in cmd)
```
The first run creates `.env` from `.env.example` and stops so you can paste your keys; run the script again to start the app.

**Or manually:**
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # Windows: copy .env.example .env, then add your keys
streamlit run app.py
```

## Deploy free (Streamlit Community Cloud)
1. Push this folder to a public GitHub repo (`.env` is git-ignored), with `app.py` at the repo root.
2. On share.streamlit.io click **New app**, pick the repo, branch `main`, main file `app.py`.
3. In **Advanced settings → Secrets** add:
   ```toml
   GROQ_API_KEY = "gsk_..."
   GEMINI_API_KEY = "..."
   ```
4. Deploy. Pushes to `main` redeploy automatically.

## Design choices
- **Hosted embeddings:** a tiny install and fast cold starts, since nothing is downloaded. The trade-off is a second external service and API rate limits.
- **NumPy instead of a vector DB:** a few hundred chunks need nothing more, and it keeps deployment trivial. Swap in FAISS or Chroma if you scale.
- **Similarity threshold:** reduces hallucinated answers to out-of-scope questions.
- **Upload cap:** at most 300 chunks are indexed per session to stay within free-tier limits (the UI warns when this applies).

## Known limits
- Document text is sent to Google (embeddings) and Groq (answers); don't upload sensitive files to the public demo.
- Free-tier rate limits apply; the app retries on 429 errors but heavy use may still be throttled.
- Scanned PDFs need OCR (not included).
- The index isn't persisted: embeddings are rebuilt whenever the uploaded files change.
- Retrieval is dense-only, so exact keyword matches (IDs, codes) can be missed.

## CV bullets
**DocChat: RAG Document Q&A (Python, Streamlit, Gemini Embeddings, Groq)**: Live Demo | GitHub
- Built an end-to-end retrieval-augmented generation app with page-aware chunking, batched Gemini embeddings (with retry/backoff) and cosine-similarity retrieval over uploaded PDF/TXT/MD files.
- Reduced hallucination with a similarity-threshold guardrail and a citation-enforcing prompt; answers stream live and expose the retrieved passages and scores for transparency.
- Deployed at zero cost on Streamlit Community Cloud using free Gemini and Groq API tiers.
