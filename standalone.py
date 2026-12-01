"""
standalone.py  --  QuickRAG Hybrid
==================================
APPROACH 2: Hybrid retrieval (BM25 + dense) + Reciprocal Rank Fusion + cross-encoder reranking.

  Ingest : file -> LangChain loader -> smaller recursive chunks (600 chars / 100 overlap)
           -> embeddings in ChromaDB (dense index)  +  BM25 keyword index built from the same chunks
  Query  : raw question -> Groq LLM refines it
           -> BM25 top-N  and  dense top-N
           -> Reciprocal Rank Fusion merges both rankings
           -> cross-encoder re-scores the fused candidates, keep best top_k
           -> Groq LLM answers from the reranked chunks
"""
import math
import os
import re
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from loguru import logger
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

load_dotenv()

# --- Configuration ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "hybrid_collection")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CANDIDATES = int(os.getenv("CANDIDATES", "10"))  # how many results each retriever returns
RRF_K = 60                                        # standard RRF constant
DATA_DIR = Path("./data")

# --- Prompts ---
SYSTEM_PROMPT = (
    "You are a precise, pragmatic assistant. Answer clearly and concisely, based strictly "
    "on the provided context. If the context is insufficient, state the limitation."
)
REFINE_TEMPLATE = (
    "Refine the following query to maximize retrieval quality from a technical corpus. "
    "Keep important keywords, names and acronyms unchanged.\n\n"
    "Raw Query:\n{query}\n\nOutput only the refined query, no commentary."
)
ANSWER_TEMPLATE = (
    "System:\n{system}\n\n"
    "User Query: {query}\nRefined Query: {refined}\n\n"
    "Reranked Context Chunks (id: content):\n{context}\n\n"
    "Task: Give a direct, well-structured answer grounded strictly in the context, "
    "citing chunk IDs inline. If the context is insufficient, say so."
)

app = FastAPI(title="QuickRAG Hybrid", version="2.0.0")


# --- Data models ---
class QueryRequest(BaseModel):
    query: str
    top_k: int = 3
    min_score: float = 0.0  # applies to the reranker score (0-1)


class ChunkResult(BaseModel):
    chunk_id: str
    score: float                    # cross-encoder relevance (0-1)
    content: str
    metadata: Dict[str, Any]
    bm25_rank: Optional[int] = None   # rank in keyword results (1 = best), None if absent
    dense_rank: Optional[int] = None  # rank in semantic results
    rrf_score: float = 0.0


class QueryResponse(BaseModel):
    refined_query: str
    top_chunks: List[ChunkResult]
    answer: str


class UploadResponse(BaseModel):
    filename: str
    status: str
    chunks_added: int


# --- Cached components ---
_vectorstore = None
_reranker = None
_bm25 = None
_bm25_items: List[Dict[str, Any]] = []


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def get_llm():
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing in environment variables.")
    return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION,
            persist_directory=CHROMA_DIR,
            embedding_function=HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL),
        )
    return _vectorstore


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def get_bm25():
    """Build the BM25 keyword index from every chunk stored in Chroma (cached)."""
    global _bm25, _bm25_items
    if _bm25 is None:
        data = get_vectorstore().get(include=["documents", "metadatas"])
        _bm25_items = [
            {"chunk_id": i, "content": d, "metadata": m or {}}
            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])
        ]
        if _bm25_items:
            _bm25 = BM25Okapi([tokenize(x["content"]) for x in _bm25_items])
    return _bm25, _bm25_items


def invalidate_bm25():
    global _bm25
    _bm25 = None


# --- Ingestion ---
def process_file(file_path: Path) -> int:
    logger.info(f"Processing file: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        docs = PyPDFLoader(str(file_path)).load()
    elif suffix in [".txt", ".md", ".log"]:
        docs = TextLoader(str(file_path), encoding="utf-8").load()
    else:
        logger.warning(f"Unsupported file type: {file_path}")
        return 0
    if not docs:
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600, chunk_overlap=100, separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata = c.metadata or {}
        c.metadata["chunk_id"] = f"{file_path.name}-chunk-{i}"
        c.metadata["source"] = str(file_path)

    get_vectorstore().add_texts(
        texts=[c.page_content for c in chunks],
        metadatas=[c.metadata for c in chunks],
        ids=[c.metadata["chunk_id"] for c in chunks],
    )
    invalidate_bm25()  # keyword index must be rebuilt to include the new chunks
    logger.info(f"Stored {len(chunks)} chunks from {file_path.name}")
    return len(chunks)


# --- Retrieval ---
def refine_query(llm: ChatGroq, raw_query: str) -> str:
    refined = llm.invoke(REFINE_TEMPLATE.format(query=raw_query)).content.strip()
    logger.info(f"Refined query: {refined}")
    return refined


def sparse_search(query: str, n: int) -> List[Dict[str, Any]]:
    """BM25 keyword search."""
    bm25, items = get_bm25()
    if bm25 is None:
        return []
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(items)), key=lambda i: scores[i], reverse=True)[:n]
    return [items[i] for i in order if scores[i] > 0]


def dense_search(query: str, n: int) -> List[Dict[str, Any]]:
    """Semantic search in ChromaDB."""
    results = get_vectorstore().similarity_search_with_relevance_scores(query, k=n)
    return [
        {"chunk_id": d.metadata.get("chunk_id", "unknown"),
         "content": d.page_content, "metadata": d.metadata}
        for d, _ in results
    ]


def reciprocal_rank_fusion(sparse: List[Dict], dense: List[Dict]) -> List[Dict]:
    """Merge two ranked lists: score = sum(1 / (k + rank)) over the lists a chunk appears in."""
    fused: Dict[str, Dict[str, Any]] = {}
    for name, lst in (("bm25_rank", sparse), ("dense_rank", dense)):
        for rank, item in enumerate(lst, start=1):
            entry = fused.setdefault(item["chunk_id"], {**item, "bm25_rank": None,
                                                        "dense_rank": None, "rrf_score": 0.0})
            entry[name] = rank
            entry["rrf_score"] += 1.0 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)


def hybrid_retrieve(query: str, top_k: int) -> List[Dict[str, Any]]:
    """BM25 + dense -> RRF -> cross-encoder rerank -> top_k."""
    sparse = sparse_search(query, CANDIDATES)
    dense = dense_search(query, CANDIDATES)
    fused = reciprocal_rank_fusion(sparse, dense)[:CANDIDATES]
    if not fused:
        return []
    logits = get_reranker().predict([(query, c["content"]) for c in fused])
    for c, s in zip(fused, logits):
        c["score"] = 1.0 / (1.0 + math.exp(-float(s)))  # sigmoid -> 0..1
    return sorted(fused, key=lambda x: x["score"], reverse=True)[:top_k]


def answer_with_context(llm, user_query: str, refined_query: str, chunks) -> str:
    context_str = "\n---\n".join(f"{c['chunk_id']}: {c['content']}" for c in chunks)
    prompt = ANSWER_TEMPLATE.format(system=SYSTEM_PROMPT, query=user_query,
                                    refined=refined_query, context=context_str)
    return llm.invoke(prompt).content.strip()


# --- Endpoints ---
@app.on_event("startup")
async def startup_event():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Server ready. Data dir: {DATA_DIR.absolute()}")


@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    try:
        safe_name = Path(file.filename).name
        file_path = DATA_DIR / safe_name
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        count = process_file(file_path)
        return UploadResponse(filename=safe_name,
                              status=f"Ingested {safe_name}: {count} chunks added to dense + BM25 indexes.",
                              chunks_added=count)
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(payload: QueryRequest):
    try:
        llm = get_llm()
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    refined = refine_query(llm, payload.query)
    chunks = hybrid_retrieve(refined, payload.top_k)
    if payload.min_score > 0:
        chunks = [c for c in chunks if c["score"] >= payload.min_score]
    if not chunks:
        return QueryResponse(refined_query=refined, top_chunks=[],
                             answer="No relevant chunks found. Upload documents first.")

    answer = answer_with_context(llm, payload.query, refined, chunks)
    return QueryResponse(
        refined_query=refined,
        top_chunks=[ChunkResult(**c) for c in chunks],
        answer=answer,
    )


@app.delete("/reset")
def reset():
    global _vectorstore
    get_vectorstore().delete_collection()
    _vectorstore = None
    invalidate_bm25()
    return {"status": "collection deleted"}


@app.get("/health")
def health():
    return {"status": "ok", "approach": "hybrid+rerank", "collection": CHROMA_COLLECTION}
