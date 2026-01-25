import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models
from openai import OpenAI


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

COLLECTION_NAME = os.getenv("COLLECTION_NAME", "papers_kb")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")


# ---- OpenAI (embeddings) ----
embed_client = OpenAI(api_key=OPENAI_API_KEY)

# ---- Qdrant ----
qdrant = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=60.0,
)

# ---- LM Studio as "OpenAI-compatible" ----
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
LMSTUDIO_MODEL = os.getenv("LMSTUDIO_MODEL", "Meta-Llama-3.1-8B-Instruct")

llm_client = OpenAI(
    base_url=LMSTUDIO_BASE_URL,
    api_key="not-needed",  # LM Studio ignores this but OpenAI client requires it
)

# ---------- helper: embed ----------
def embed_text(text: str):
    return embed_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    ).data[0].embedding

# ---------- helper: retrieve context ----------
def retrieve_context(query: str, top_k: int = 5):
    query_vec = embed_text(query)
    results = qdrant.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vec,
        limit=top_k,
    )
    return results

# ---------- helper: build prompt ----------
def build_prompt(query: str, results, max_chars: int = 4000):
    context_parts = []
    total_len = 0

    for r in results:
        text = (r.payload or {}).get("text", "")
        if not text:
            continue
        if total_len + len(text) > max_chars:
            break
        context_parts.append(text)
        total_len += len(text)

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are an expert assistant answering questions based ONLY on the provided context from academic papers.

CONTEXT:
{context}

Question: {query}

Answer clearly and concisely. If the context does not contain the answer, say you are not sure based on the provided documents.
"""

    return prompt

# ---------- main QA function ----------
def answer_question(query: str, top_k: int = 5):
    print(f"\n🔎 Question: {query}")
    results = retrieve_context(query, top_k=top_k)

    if not results:
        print("⚠️ No relevant chunks found in Qdrant.")
        return

    # Build LM prompt from retrieved docs
    prompt = build_prompt(query, results)

    # Call LM Studio model
    response = llm_client.chat.completions.create(
        model=LMSTUDIO_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful academic assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=512,
    )

    answer = response.choices[0].message.content
    print("\n🧠 Answer:")
    print(answer)

    print("\n📚 Top sources:")
    for i, r in enumerate(results, start=1):
        payload = r.payload or {}
        print(f"- #{i} | score={r.score:.4f} | source={payload.get('source_pdf', payload.get('doc_id', 'Unknown'))}")


if __name__ == "__main__":
    # Try any question your prof might ask :)
    answer_question("What are the main concerns about using AI in education?")

