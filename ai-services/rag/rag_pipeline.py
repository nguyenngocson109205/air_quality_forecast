from pathlib import Path
import json
import faiss
import requests

from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]

VECTOR_DIR = ROOT / "vector_store"

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


model = SentenceTransformer(
    EMBEDDING_MODEL
)


index = faiss.read_index(
    str(VECTOR_DIR / "index.faiss")
)


metadata = json.loads(
    (VECTOR_DIR / "metadata.json").read_text(
        encoding="utf-8"
    )
)

def ask_llm(question, context):

    prompt = f"""
Bạn là trợ lý về chất lượng không khí.

Chỉ trả lời dựa trên context được cung cấp.
Nếu context không đủ thông tin, hãy nói rằng chưa có đủ dữ liệu.

Context:
{context}

Câu hỏi:
{question}

Trả lời bằng tiếng Việt, ngắn gọn và dễ hiểu.
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen3:4b",
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    return data["response"]

def rag_answer(question):

    results = retrieve(
        question,
        top_k=3
    )

    context = "\n\n".join(
        result["text"]
        for result in results
    )

    answer = ask_llm(
        question,
        context
    )

    return answer, results

def retrieve(query, top_k=3):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx == -1:
            continue

        item = metadata[idx]

        results.append({
            "score": float(score),
            "source": item["source"],
            "text": item["text"]
        })

    return results


if __name__ == "__main__":

    while True:

        question = input(
            "\nNhập câu hỏi (exit để thoát): "
        )

        if question.lower() in [
            "exit",
            "quit",
            "q"
        ]:
            break

        answer, results = rag_answer(
            question
        )

        print("\nCâu trả lời:\n")
        print(answer)

        print("\nNguồn được retrieve:")

        for result in results:
            print(
                "-",
                result["source"],
                "| score:",
                round(
                    result["score"],
                    4
                )
            )