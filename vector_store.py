import os
import chromadb

# Always save the database inside the project's vector_db folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "vector_db")

COLLECTION_NAME = "documents"

# PersistentClient saves data to disk, so it survives restarts
client = chromadb.PersistentClient(path=DB_PATH)


def get_collection():
    """Open the collection (create it if it does not exist yet)."""
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}   # measure closeness using cosine distance
    )


def add_document(filename, chunks, embeddings):
    """
    Save all chunks of one document into the database.
    If the same filename was stored before, the old chunks are removed first.
    """
    collection = get_collection()

    # Remove old chunks of this file so we never store duplicates
    collection.delete(where={"source": filename})

    ids = [f"{filename}_{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": filename, "chunk_number": i + 1}
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=[e.tolist() for e in embeddings],
        metadatas=metadatas
    )


def search(query_embedding, n_results=3, source=None):
    """
    Find the chunks closest in meaning to the question.

    source : if given, only search inside that one document.
    Returns a list of dictionaries with text, source, chunk number and score.
    """
    collection = get_collection()

    if source:
        where = {"source": source}
        available = len(collection.get(where=where)["ids"])
    else:
        where = None
        available = collection.count()

    if available == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(n_results, available),
        where=where
    )

    found = []
    for i in range(len(results["documents"][0])):
        found.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "chunk_number": results["metadatas"][0][i]["chunk_number"],
            "score": 1 - results["distances"][0][i]
        })

    return found


def count_chunks():
    """How many chunks are stored in total."""
    return get_collection().count()


def get_document_stats():
    """Return a dictionary: document name -> number of chunks."""
    data = get_collection().get(include=["metadatas"])

    stats = {}
    for m in data["metadatas"]:
        name = m["source"]
        stats[name] = stats.get(name, 0) + 1

    return dict(sorted(stats.items()))


def list_documents():
    """Names of all documents stored in the database."""
    return list(get_document_stats().keys())


def delete_document(filename):
    """Remove one document (all of its chunks) from the database."""
    get_collection().delete(where={"source": filename})


def clear_database():
    """Delete everything (useful while testing)."""
    client.delete_collection(COLLECTION_NAME)