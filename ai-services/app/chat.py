from pydantic import BaseModel

from rag.rag_pipeline import rag_answer


class ChatRequest(BaseModel):
    message: str


def chat_with_rag(message: str):
    answer, sources = rag_answer(message)

    return {
        "reply": answer,
        "sources": [
            {
                "source": item["source"],
                "score": round(item["score"], 4)
            }
            for item in sources
        ]
    }