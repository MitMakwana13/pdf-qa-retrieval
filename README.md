# PDF Q&A with Local Retrieval

Ask questions about a PDF and get answers **copied word for word from the document, with page numbers**. Retrieval uses local embeddings and FAISS; no API key and no paid service. After the embedding model is downloaded once, everything runs offline.

![PDF Q&A screenshot](docs/screenshot.png)

## The problem and the approach

Reading a long PDF to find one fact is slow, and asking a general chatbot risks answers the document never says. This tool does the opposite of free-form generation: it finds the passages most similar to your question and returns the exact sentences that best match, each cited with its page. If nothing in the PDF is similar enough, it says so instead of guessing.

## Run it

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py                   # opens http://localhost:8501
```

Upload any text-based PDF, or click **"Or try the demo PDF"** to load `docs/sample_handbook.pdf`, a 4-page handbook written for this repo (regenerate it with `python scripts/make_sample_pdf.py`). A question can also be linked directly: <http://localhost:8501/?demo=1&q=Are+helmets+required%3F>.

The first run downloads `all-MiniLM-L6-v2` (about 90 MB) from Hugging Face; after that no network is needed.

The same pipeline is available from the command line:

```bash
python -m pdfqa docs/sample_handbook.pdf "Can I get a refund after joining?"
# - Members may cancel within 14 days of joining and receive a full refund.  [page 2]

python -m pdfqa docs/sample_handbook.pdf   # interactive: one question per line
```

Tests and evaluation:

```bash
pytest                          # 23 tests; one integration test uses the real model
python scripts/evaluate.py      # hand-labelled questions on the demo PDF (results below)
```

## How it works

```mermaid
flowchart LR
    A[PDF bytes] --> B[extract.py<br/>PyMuPDF text blocks<br/>per page]
    B --> C[chunking.py<br/>~180-word chunks of whole<br/>sentences, 40-word overlap]
    C --> D[retriever.py<br/>MiniLM embeddings<br/>FAISS inner-product index]
    Q[Question] --> D
    D -->|top 4 passages| E[answer.py<br/>rank their sentences<br/>against the question]
    E --> F[Sentences + page numbers<br/>or 'not found']
```

| File | Responsibility |
|---|---|
| `pdfqa/extract.py` | Validates the upload and extracts text blocks per page. Rejects non-PDFs, corrupt and password-protected files, and image-only PDFs (with a pointer to OCR). |
| `pdfqa/chunking.py` | Splits each page into chunks of whole sentences with overlap. Every chunk belongs to exactly one page, so citations are exact. |
| `pdfqa/retriever.py` | Embeds chunks with `all-MiniLM-L6-v2` (normalised, so inner product is cosine similarity) and searches a FAISS `IndexFlatIP`. |
| `pdfqa/answer.py` | Re-scores the sentences of the top 4 passages against the question and returns the best ones, or "not found" below a threshold. |
| `app.py` / `pdfqa/__main__.py` | Streamlit UI and CLI over the same functions. |

## Design choices and trade-offs

- **Extractive, not generative.** The answer is made only of sentences that exist in the PDF, so it cannot invent facts, and every sentence carries its page. The cost: answers are not rephrased or combined, and a question whose answer spans several sentences gets the closest ones, not a summary.
- **Sentence-level answer, chunk-level retrieval.** Chunks (~180 words) give the embedding enough context to find the right region; sentences give a precise answer. Scoring the answer on sentences fixed a real problem: "Are helmets required?" matched a passage mostly about ride times (passage score 0.16) but the helmet sentence itself (0.76).
- **Chunks are whole sentences inside text blocks.** Headings and table cells are separate PyMuPDF blocks, so they are never glued onto the following sentence. Chunks stay under MiniLM's 256-token limit, so nothing is silently truncated.
- **Three-way confidence instead of one cut-off.** Best sentence similarity below 0.40 → "not found"; 0.40–0.55 → shown with a *weak match* warning; above 0.55 → normal answer. Cosine similarity measures *topic*, not *whether the sentence answers the question*, so the middle band is shown honestly rather than hidden or presented as certain. The thresholds were set by hand on the demo PDF and are not tuned for other documents.
- **Exact FAISS search (`IndexFlatIP`).** A single PDF yields hundreds to a few thousand chunks, where exact search is instant; approximate indexes would add parameters without a speed benefit.
- **`all-MiniLM-L6-v2`.** Small (~90 MB), fast on CPU, and good enough for English semantic search. A larger model would likely retrieve better at the cost of speed and download size.

### Why retrieval instead of giving the whole PDF to a model?

- **Grounding and citations:** the answer can be traced to specific pages; with a whole-document prompt there is no reliable link between a claim and its source.
- **Scale:** a long PDF does not fit in a small model's context, and even large context windows get slower and more expensive as the document grows. Retrieval cost per question stays roughly constant.
- **Focus:** the model or ranking step only sees the few passages that matter, which reduces answers drawn from irrelevant parts of the document.
- **Local and free:** embeddings and search run on a laptop CPU with no API key.

## Evaluation on the demo PDF

`scripts/evaluate.py` asks 16 questions the demo handbook answers and 8 it does not. This is a sanity check on one 4-page document written for this repo, **not a benchmark**.

| Question set | Result |
|---|---|
| Answerable (16) | 14 correct top sentence with the right page; 2 wrong (below) |
| Not answerable (8) | 5 "not found", 3 shown with the weak-match warning, 0 answered with confidence |

The two misses:

- *"When was the club founded?"* The correct sentence ("…founded in 2011") ranks second, behind a general sentence about the club, and the result is flagged weak.
- *"How many guest passes does the Family tier get?"* This is the table failure described next.

## Failure case

**The tool will perform poorly on scanned PDFs without an OCR layer, and retrieval can miss answers when the document uses ambiguous wording or tables.**

Both are reproducible with the demo files:

1. **Scanned PDF.** `python scripts/make_sample_pdf.py --scanned` writes an image-only copy of the handbook. Uploading it gives *"No text layer was found. This looks like a scanned or image-only PDF; run it through OCR first."* The tool refuses rather than answering from nothing, but it cannot answer anything.
2. **Table.** Page 3 has a fee table. PyMuPDF extracts it row by row as `Tier Annual fee Guest passes` / `Family 90 euros 6`, losing the link between column headers and values. Asked *"How many guest passes does the Family tier get?"*, the tool confidently returns the header row `Tier Annual fee Guest passes [p. 3]`: the right page, but not the answer. The value (6) is visible only in the retrieved passage shown under the answer.

## Limitations

- English-focused embedding model; thresholds hand-set on a single small document.
- Similarity is not entailment: on-topic sentences that do not answer the question can still be shown (flagged as weak).
- No OCR, no table structure, no figures or equations.
- The index lives in memory per session; large PDFs are re-embedded when the app restarts.

## Possible improvements

- **OCR** for scanned pages (e.g. `ocrmypdf` or Tesseract) before extraction.
- **Hybrid retrieval:** combine BM25 keyword search with embeddings, which helps with exact terms, numbers and names.
- **Reranking** retrieved passages with a cross-encoder, which judges question–passage relevance better than cosine similarity.
- **Table-aware extraction** (PyMuPDF `find_tables()` or pdfplumber) that turns rows into "Family: annual fee 90 euros, guest passes 6" sentences.
- **Citations at finer grain**, such as highlighting the sentence on a rendered page image.
- **Optional LLM answer layer** that writes a short answer *only* from the retrieved sentences and keeps their page citations, with the extractive answer as fallback.

## Project layout

```
app.py                     Streamlit UI
pdfqa/                     extraction, chunking, retrieval, answering, CLI
scripts/make_sample_pdf.py writes the demo PDF (original text, no copyrighted content)
scripts/evaluate.py        labelled question set for the demo PDF
tests/                     pytest suite (small PDFs are generated in memory)
docs/                      demo PDF and screenshot
```

## Author

Mit Makwana · MSc Artificial Intelligence, AURO University · [Portfolio](https://mit-portfolio-nu.vercel.app/)
