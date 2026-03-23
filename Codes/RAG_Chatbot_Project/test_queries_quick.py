"""Quick test of chatbot queries against existing vector DB."""
from rag_chatbot import init_chatbot, ask_question
from config import TEST_QUERIES
import time

init_chatbot()
print("Chatbot initialized. Testing queries...")
print("=" * 70)

for i, q in enumerate(TEST_QUERIES, 1):
    print(f"Query {i}: {q}")
    print("-" * 70)
    start = time.time()
    try:
        r = ask_question(q)
        dur = time.time() - start
        answer = r["answer"][:300]
        sources = r["sources"]
        chunks = r["retrieved_chunks_count"]
        quality = r["retrieval_quality"]["quality_status"]
        print(f"Answer: {answer}...")
        print(f"Sources: {len(sources)} | Chunks: {chunks} | Quality: {quality} | Time: {dur:.1f}s")
    except Exception as e:
        print(f"ERROR: {e}")
    print("=" * 70)

print("All queries tested!")
