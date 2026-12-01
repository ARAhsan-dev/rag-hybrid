# QuickRAG Hybrid: BM25 + Dense Retrieval with Rank Fusion and Reranking

RAG approach 2. Combines keyword and semantic search, merges the results, then reranks them with a cross-encoder before generation.

## Approach
| Stage | What happens |
|---|---|
| Document processing | PDF / `.txt` / `.md` / `.log` loaded with LangChain loaders |
| Chunking | `RecursiveCharacterTextSplitter`, 600 characters, 100 overlap (smaller chunks for precision) |
| Indexing | Two indexes over the same chunks: ChromaDB embeddings (dense) and BM25 (sparse) |
| Retrieval | Top 10 from each index, merged with **Reciprocal Rank Fusion** (`score = Σ 1/(60+rank)`) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores each (query, chunk) pair, keeps best `top_k` |
| Generation | Groq (`llama-3.3-70b-versatile`) answers from the reranked chunks and cites chunk IDs |

**How it differs from the Dense repo:** adds exact-term matching (BM25), rank fusion, and a second-stage reranker. Responses include each chunk's `bm25_rank`, `dense_rank`, `rrf_score` and rerank `score`, so you can see why it was chosen.

## Document collection
`sample_docs/` holds 7 short articles on NLP/RAG topics. You can also upload your own PDFs or text files through `/upload`.

## Setup (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then add your GROQ_API_KEY (free at https://console.groq.com/keys)
```
Or just double-click `start.bat`. See `COMMANDS.txt` for details.

## Run
```powershell
python demo.py                                              # shows BM25 ids, dense ids, RRF and rerank results
uvicorn standalone:app --reload --host 0.0.0.0 --port 8000  # API at http://localhost:8000/docs
```
The demo's retrieval stages work without a key; refinement and the final answer need `GROQ_API_KEY`.

## API
| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | health check |
| POST | `/upload` | ingest into both indexes |
| POST | `/query` | `{ "query": "...", "top_k": 3, "min_score": 0.0 }` |
| DELETE | `/reset` | clear the index |

## Dependencies
Everything in the Dense repo plus `rank-bm25` (sentence-transformers also provides the cross-encoder). See `requirements.txt`.

## Files
`standalone.py` (backend) · `demo.py` (stage-by-stage demo) · `index.html` (pipeline overview) · `sample_docs/` · `start.bat` · `COMMANDS.txt` · `.env.example`
