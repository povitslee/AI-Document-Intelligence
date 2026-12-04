import ollama

MODEL_NAME = "llama3.2:3b"

NOT_FOUND_MESSAGE = "I could not find the answer in the uploaded documents."


def build_prompt(question, matches):
    """
    Combine the retrieved chunks and the question into one prompt.
    matches : list of dictionaries returned by search() in vector_store.py
    """
    context = ""
    for match in matches:
        context += (
            f"[Source: {match['source']}, Chunk {match['chunk_number']}]\n"
            f"{match['text']}\n\n"
        )

    prompt = f"""You are a helpful assistant that answers questions using ONLY the document excerpts below.

Rules:
- Use only the information in the excerpts.
- If the answer is not in the excerpts, reply exactly: "{NOT_FOUND_MESSAGE}"
- Do not use outside knowledge and do not guess.
- Keep the answer clear and short.

Document excerpts:
{context}
Question: {question}

Answer:"""

    return prompt


def generate_answer(question, matches):
    """Send the prompt to the local Llama model and return its answer."""

    prompt = build_prompt(question, matches)

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0}   # 0 = stick to the facts, no creativity
        )
        return response["message"]["content"].strip()

    except Exception as e:
        raise RuntimeError(
            "Could not reach Ollama. Make sure Ollama is running and that "
            f"you ran 'ollama pull {MODEL_NAME}'. Details: {e}"
        )
    