def chunk_text(text, chunk_size=500, overlap=100):
    """
    Split text into overlapping chunks.

    text       : the full document text
    chunk_size : maximum number of characters in one chunk
    overlap    : number of characters repeated from the previous chunk
    """

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    # Clean up extra spaces and line breaks
    text = " ".join(text.split())

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size

        # If this is not the last chunk, try to end at a full sentence
        if end < len(text):
            last_period = text.rfind(". ", start, end)

            # Only use the sentence end if it is past the halfway point
            if last_period > start + chunk_size // 2:
                end = last_period + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Stop when we reach the end of the text
        if end >= len(text):
            break

        # Move forward, but step back by "overlap" characters
        start = end - overlap

    return chunks