from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(chunks):
    """
    Convert a list of text chunks into a list of embeddings.

    chunks : list of strings
    returns: list of vectors (each vector is a list of 384 numbers)
    """

    embeddings = model.encode(chunks)

    return embeddings

def create_query_embedding(question):
    """convert a single question into an question embedding
    we use this in module 4 to search for matching chunks
    """
    return model.encode([question])[0]
