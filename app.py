import streamlit as st
from document_processor import extract_text
from chunker import chunk_text
from embedder import create_embeddings, create_query_embedding
from vector_store import (
    add_document,
    search,
    count_chunks,
    get_document_stats,
    delete_document,
    clear_database
)
from llm import generate_answer, NOT_FOUND_MESSAGE
from history import save_qa, get_history, clear_history

# If the best matching chunk scores below this, we skip the AI.
MIN_SIMILARITY = 0.20

st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="📄"
)

st.title("AI Document Intelligence System")

# ---------- Memory for the chat ----------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show a one-time message left over from before a page refresh
if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))


def show_sources(sources):
    """Display the source references under an answer."""
    if not sources:
        return
    with st.expander("Sources"):
        for s in sources:
            st.markdown(f"**{s['label']}**")
            st.write(s["text"])


# ---------- Sidebar: document management ----------

st.sidebar.header("Documents")
st.sidebar.write("Total chunks stored:", count_chunks())

document_stats = get_document_stats()

if document_stats:
    for name, number_of_chunks in document_stats.items():
        st.sidebar.write(f"**{name}** ({number_of_chunks} chunks)")
        if st.sidebar.button("Delete", key=f"delete_{name}"):
            delete_document(name)
            st.session_state.flash = f"Deleted '{name}'."
            st.rerun()
else:
    st.sidebar.write("None yet")

st.sidebar.header("Controls")

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()

if st.sidebar.button("Clear All Documents"):
    clear_database()
    st.session_state.messages = []
    st.rerun()

# ---------- Upload and process documents ----------

with st.expander("Upload and process documents", expanded=(count_chunks() == 0)):

    uploaded_files = st.file_uploader(
        "Upload one or more PDF or Word documents",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )

    if uploaded_files:

        ready_documents = []   # list of (filename, text)

        for uploaded_file in uploaded_files:
            try:
                text = extract_text(uploaded_file)

                if text.strip():
                    ready_documents.append((uploaded_file.name, text))
                    st.write(f"✅ {uploaded_file.name}: {len(text)} characters")
                else:
                    st.warning(f"{uploaded_file.name}: no readable text found, skipped.")

            except Exception as e:
                st.error(f"{uploaded_file.name}: {e}")

        if ready_documents:

            chunk_size = st.slider(
                "Chunk size (characters)",
                min_value=300,
                max_value=1500,
                value=500,
                step=50
            )

            overlap = st.slider(
                "Overlap (characters)",
                min_value=0,
                max_value=200,
                value=100,
                step=10
            )

            # Chunk every document and show a summary
            all_chunks = {}
            for name, text in ready_documents:
                all_chunks[name] = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
                st.write(f"{name}: {len(all_chunks[name])} chunks")

            if st.button("Create Embeddings and Store All Documents"):

                with st.spinner("Creating embeddings and saving... please wait"):
                    for name, chunks in all_chunks.items():
                        embeddings = create_embeddings(chunks)
                        add_document(name, chunks, embeddings)

                st.session_state.flash = (
                    f"Stored {len(all_chunks)} document(s) in the vector database!"
                )
                st.rerun()

# ---------- Chat ----------

st.divider()
st.header("Chat with your documents")

if count_chunks() == 0:
    st.info("The database is empty. Upload a document and store it first.")

# Choose which document to search
search_options = ["All documents"] + list(get_document_stats().keys())
selected_scope = st.selectbox("Search in", search_options)
selected_source = None if selected_scope == "All documents" else selected_scope

# Show all earlier messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        show_sources(message.get("sources"))

# The chat box (stays at the bottom of the page)
question = st.chat_input(
    "Ask a question about your documents",
    disabled=(count_chunks() == 0)
)

if question:

    # 1. Show and save the user's question
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # 2. Find the answer
    with st.chat_message("assistant"):

        sources = []

        with st.spinner("Searching your documents..."):
            query_embedding = create_query_embedding(question)
            matches = search(query_embedding, n_results=3, source=selected_source)

        best_score = matches[0]["score"] if matches else 0

        if best_score < MIN_SIMILARITY:
            answer = NOT_FOUND_MESSAGE

        else:
            try:
                with st.spinner("Llama 3.2 is writing the answer..."):
                    answer = generate_answer(question, matches)

                if NOT_FOUND_MESSAGE not in answer:
                    sources = [
                        {
                            "label": (
                                f"{m['source']} - Chunk {m['chunk_number']} "
                                f"(similarity: {m['score']:.2f})"
                            ),
                            "text": m["text"]
                        }
                        for m in matches
                    ]

            except RuntimeError as e:
                answer = str(e)

        st.write(answer)
        show_sources(sources)

    # 3. Keep it on screen
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })

    # 4. Save it permanently in the history database
    save_qa(
        question,
        answer,
        [s["label"] for s in sources],
        selected_scope
    )

# ---------- Saved history ----------

st.divider()
st.header("Question History")

history = get_history(limit=50)

if not history:
    st.info("No questions asked yet.")
else:
    for entry in history:
        title = f"{entry['asked_at']}  |  {entry['question']}"
        with st.expander(title):
            st.write(f"**Searched in:** {entry['scope']}")
            st.write(f"**Answer:** {entry['answer']}")
            if entry["sources"]:
                st.write("**Sources:**")
                for label in entry["sources"]:
                    st.write("•", label)

    if st.button("Clear History"):
        clear_history()
        st.rerun()