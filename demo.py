"""Command-line demo of every stage (no server needed).
Retrieval works without a key; refinement + answer need GROQ_API_KEY in .env."""
from pathlib import Path
import standalone as rag

QUESTIONS = [
    "How does Reciprocal Rank Fusion combine rankings?",
    "Why is BM25 good for acronyms and rare terms?",
    "What does a cross-encoder do?",
]

print("=== STAGE 1-3: process, chunk, index (Chroma dense + BM25) ===")
for f in sorted(Path("sample_docs").glob("*.txt")):
    n = rag.process_file(f)
    print(f"  {f.name}: {n} chunk(s) stored")

llm = rag.get_llm() if rag.GROQ_API_KEY else None
for q in QUESTIONS:
    print(f"\n=== QUESTION: {q}")
    refined = rag.refine_query(llm, q) if llm else q
    print(f"[refined query] {refined}")
    print("[BM25 top ids ]", [c["chunk_id"] for c in rag.sparse_search(refined, 5)])
    print("[Dense top ids]", [c["chunk_id"] for c in rag.dense_search(refined, 5)])
    chunks = rag.hybrid_retrieve(refined, 3)
    print("[after RRF + cross-encoder rerank]")
    for c in chunks:
        print(f"   rerank={c['score']:.2f} rrf={c['rrf_score']:.4f} "
              f"bm25#{c['bm25_rank']} dense#{c['dense_rank']}  {c['chunk_id']}")
    if llm:
        print("[answer]", rag.answer_with_context(llm, q, refined, chunks))
    else:
        print("[answer] skipped (set GROQ_API_KEY in .env)")
