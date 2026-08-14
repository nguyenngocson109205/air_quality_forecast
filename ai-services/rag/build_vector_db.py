from pathlib import Path
import json
import faiss

from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]

DOCUMENT_DIR = ROOT / "rag" / "documents"
VECTOR_DIR = ROOT / "vector_store"

VECTOR_DIR.mkdir(exist_ok=True)


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


def read_documents():

    documents = []

    for file_path in DOCUMENT_DIR.glob("*.txt"):

        text = file_path.read_text(
            encoding="utf-8"
        )

        documents.append({
            "source": file_path.name,
            "text": text
        })

    return documents


def chunk_text(text):

    lines = text.splitlines()

    chunks = []
    current_chunk = []

    for line in lines:

        line = line.strip()

        if not line:
            continue

        # Gặp heading mới thì chốt chunk cũ
        if line.startswith("##"):

            if current_chunk:
                chunks.append(
                    "\n".join(current_chunk)
                )

            current_chunk = [line]

        else:
            current_chunk.append(line)

    if current_chunk:
        chunks.append(
            "\n".join(current_chunk)
        )

    return chunks
def build_chunks(documents):

    metadata = []

    chunk_id = 0

    for document in documents:

        chunks = chunk_text(
            document["text"]
        )

        for chunk in chunks:

            metadata.append({

                "id": chunk_id,

                "source":
                    document["source"],

                "text":
                    chunk

            })

            chunk_id += 1

    return metadata


documents = read_documents()

print(
    f"Loaded {len(documents)} documents"
)


metadata = build_chunks(
    documents
)

print(
    f"Created {len(metadata)} chunks"
)


print(
    "Loading embedding model..."
)

model = SentenceTransformer(
    EMBEDDING_MODEL
)


texts = [
    item["text"]
    for item in metadata
]


print(
    "Creating embeddings..."
)

embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)


dimension = embeddings.shape[1]


index = faiss.IndexFlatIP(
    dimension
)

index.add(
    embeddings
)


faiss.write_index(
    index,
    str(
        VECTOR_DIR
        / "index.faiss"
    )
)


(
    VECTOR_DIR
    / "metadata.json"
).write_text(

    json.dumps(
        metadata,
        indent=2,
        ensure_ascii=False
    ),

    encoding="utf-8"
)


print("\nDone")

print(
    "Saved:",
    VECTOR_DIR / "index.faiss"
)

print(
    "Saved:",
    VECTOR_DIR / "metadata.json"
)