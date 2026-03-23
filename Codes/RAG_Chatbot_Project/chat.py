"""Interactive chat interface for the RAG Chatbot."""
from rag_chatbot import init_chatbot, ask_question

init_chatbot()

print("\n" + "=" * 60)
print("  RAG Chatbot - Interactive Mode")
print("  Type your question and press Enter.")
print("  Type 'quit' or 'exit' to stop.")
print("=" * 60 + "\n")

while True:
    try:
        query = input("You: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")
        break

    if not query:
        continue
    if query.lower() in ("quit", "exit", "q"):
        print("Goodbye!")
        break

    try:
        r = ask_question(query)
        answer = r["answer"]
        sources = r["sources"]
        quality = r["retrieval_quality"]["quality_status"]
        print(f"\nBot: {answer}")
        print(f"  [Sources: {len(sources)} | Quality: {quality}]\n")
    except Exception as e:
        print(f"\nError: {e}\n")
