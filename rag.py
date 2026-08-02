import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from rank_bm25 import BM25Okapi

# ==================================================
# Load Environment Variables
# ==================================================

load_dotenv()

# ==================================================
# Load PDF
# ==================================================

loader = PyPDFLoader("venv/documents/notes.pdf")
docs = loader.load()

print(f"Loaded {len(docs)} pages")

# ==================================================
# Split Into Chunks
# ==================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

for chunk in chunks:
    chunk.metadata["page"] = chunk.metadata.get("page", 0)

    chunk.metadata["source"] = os.path.basename(
        chunk.metadata.get("source", "Unknown")
    )

    chunk.metadata["chunk_length"] = len(
        chunk.page_content
    )

print(f"Created {len(chunks)} chunks")

# ==================================================
# BM25 Keyword Index
# ==================================================

tokenized_chunks = [
    chunk.page_content.lower().split()
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_chunks)

print("BM25 index ready!")

# ==================================================
# Create Embeddings
# ==================================================

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

def semantic_search(
    query,
    vectorstore,
    k=8,
    threshold=0.8
):
    results = vectorstore.similarity_search_with_score(
        query,
        k=k
    )

    filtered_docs = []

    for doc, score in results:

        print(
            f"Similarity Score: {score:.4f}"
        )

        if score < threshold:
            filtered_docs.append(doc)

    return filtered_docs

# ==================================================
# Create FAISS Vector Store
# ==================================================

FAISS_INDEX_PATH = "faiss_index"

# ==================================================
# Create or Load FAISS Vector Store
# ==================================================

if os.path.exists(FAISS_INDEX_PATH):
    print("Loading existing FAISS index...")

    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

else:
    print("Creating new FAISS index...")

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local(FAISS_INDEX_PATH)

    print("FAISS index saved to disk!")

# ==================================================
# Retriever
# ==================================================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 8}
)

print("Vector database ready!")

# ==================================================
# LLM
# ==================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# ==================================================
# Reranker
# ==================================================

reranker = CrossEncoder(
    "BAAI/bge-reranker-base"
)

# ==================================================
# Conversation Memory (bounded)
# ==================================================

# Only the last MAX_TURNS exchanges are kept verbatim.
# Anything older gets folded into a single rolling summary
# instead of being kept (and re-sent) forever.
MAX_TURNS = 6  # 6 user+assistant pairs = 12 raw entries

chat_history = []       # list of "User: ..." / "Assistant: ..." strings, most recent turns only
rolling_summary = ""    # running summary of everything older than the window


def summarize_history(llm, existing_summary, turns_to_fold):
    """
    Fold older turns into a single rolling summary so we never
    resend the full conversation history to the LLM.
    """

    turns_text = "\n".join(turns_to_fold)

    summary_prompt = f"""
You are maintaining a running summary of a conversation
between a user and an assistant, for the purpose of
preserving context in a retrieval system.

Update the existing summary to incorporate the new turns
below. Keep it concise (a few sentences), preserve facts,
names, and any decisions or preferences the user expressed.
Drop small talk and anything not useful for answering future
questions.

Existing Summary:
{existing_summary if existing_summary else "(none yet)"}

New Turns:
{turns_text}

Updated Summary:
"""

    return llm.invoke(summary_prompt).content.strip()


def add_to_history(chat_history, rolling_summary, question, answer, llm, max_turns=MAX_TURNS):
    """
    Append a new turn, then enforce the history cap. If we've
    exceeded max_turns, fold the oldest turn(s) into the rolling
    summary and drop them from chat_history.

    Returns updated (chat_history, rolling_summary).
    """

    chat_history.append(f"User: {question}")
    chat_history.append(f"Assistant: {answer}")

    # Each turn = 2 entries (User + Assistant)
    max_entries = max_turns * 2

    if len(chat_history) > max_entries:
        overflow_count = len(chat_history) - max_entries

        # Keep overflow as full turns (even number of entries)
        if overflow_count % 2 != 0:
            overflow_count += 1

        turns_to_fold = chat_history[:overflow_count]
        chat_history = chat_history[overflow_count:]

        rolling_summary = summarize_history(
            llm,
            rolling_summary,
            turns_to_fold
        )

    return chat_history, rolling_summary


def build_history_text(rolling_summary, chat_history):
    """
    Combine the rolling summary (older context) with the
    recent verbatim turns into one bounded string for prompts.
    """

    parts = []

    if rolling_summary:
        parts.append(f"Summary of earlier conversation:\n{rolling_summary}")

    if chat_history:
        parts.append("\n".join(chat_history))

    return "\n\n".join(parts)


# ==================================================
# Multi-Query Retrieval
# ==================================================

def retrieve_with_multi_query(
    question,
    vectorstore,
    bm25,
    chunks,
    llm
):
    multi_query_prompt = f"""
You are helping a retrieval system.

Generate 4 different search queries that
might retrieve useful information for
answering the user's question.

Return ONLY the queries.
One query per line.

Question:
{question}
"""

    query_response = llm.invoke(
        multi_query_prompt
    ).content.strip()

    search_queries = [
        q.strip()
        for q in query_response.split("\n")
        if q.strip()
    ]

    search_queries.insert(
        0,
        question
    )

    print("\nGenerated Search Queries:")

    for q in search_queries:
        print(f"- {q}")

    all_docs = []

    for query in search_queries:

        vector_docs = semantic_search(
        query,
        vectorstore,
        k=8,
        threshold=0.8
    )

        # Keyword Search
        keyword_docs = bm25_search(
            query,
            bm25,
            chunks,
            top_k=10
        )

        all_docs.extend(vector_docs)
        all_docs.extend(keyword_docs)

    unique_docs = []
    seen = set()

    for doc in all_docs:

        text = doc.page_content

        if text not in seen:
            seen.add(text)
            unique_docs.append(doc)

    return unique_docs[:50]

def bm25_search(
    query,
    bm25,
    chunks,
    top_k=10
):
    """
    Retrieve chunks using BM25 keyword search.
    """

    tokenized_query = query.lower().split()

    scores = bm25.get_scores(
        tokenized_query
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    return [
        chunks[i]
        for i in ranked_indices[:top_k]
    ]

def rerank_documents(
    question,
    documents,
    reranker,
    top_k=5
):
    """
    Rerank retrieved documents using a CrossEncoder.
    """

    pairs = [
        (question, doc.page_content)
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    print("\nTop Reranked Chunks:")

    for i, (_, score) in enumerate(
        ranked[:top_k],
        start=1
    ):
        print(
            f"{i}. Score: {score:.4f}"
        )

    return [
        doc
        for doc, _ in ranked[:top_k]
    ]

# ==================================================
# Chat Loop
# ==================================================

while True:

    question = input("\nAsk a question (or type 'quit'): ")

    if question.lower() == "quit":
        break

    # ==============================================
    # Build History String (bounded: summary + recent turns)
    # ==============================================

    history_text = build_history_text(rolling_summary, chat_history)

    # ==============================================
    # Rewrite Follow-Up Questions
    # ==============================================

    rewrite_prompt = f"""
You are helping a retrieval system.

Given the conversation history and the
latest question, rewrite the question
so that it is completely standalone.

Conversation History:
{history_text}

Latest Question:
{question}

Standalone Question:
"""

    standalone_question = llm.invoke(
        rewrite_prompt
    ).content.strip()

    print("\nSearching for:")
    print(standalone_question)

    # ==============================================
    # Multi-Query Retrieval
    # ==============================================

    retrieved_docs = retrieve_with_multi_query(
        standalone_question,
        vectorstore,
        bm25,
        chunks,
        llm
    )

    relevant_docs = rerank_documents(
        standalone_question,
        retrieved_docs,
        reranker,
        top_k=5
    )

    # ==============================================
    # Build Context With Page Labels
    # ==============================================

    context_parts = []

    for doc in relevant_docs:

        page = doc.metadata.get("page", 0)

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        context_parts.append(
            f"""
        Source: {source}
        Page: {page + 1}

        {doc.page_content}
        """
        )

    context = "\n\n".join(context_parts)

    # ==============================================
    # Generate Answer
    # ==============================================

    answer_prompt = f"""
You are a helpful assistant.

Answer the question using ONLY
the provided context.

If the answer cannot be found
in the context, say:

"I couldn't find that in the document."

Context:
{context}

Question:
{standalone_question}

When possible, reference the page
numbers that support your answer.
"""

    response = llm.invoke(answer_prompt)

    # ==============================================
    # Display Answer
    # ==============================================

    print("\nAnswer:")
    print(response.content)

    # ==============================================
    # Display Sources
    # ==============================================

    print("\nSources:")

    seen = set()

    for doc in relevant_docs:

        source = os.path.basename(
            doc.metadata.get("source", "Unknown")
        )

        page = doc.metadata.get("page", 0)

        citation = (source, page)

        if citation not in seen:
            seen.add(citation)

            print(
                f"- {source}, Page {page + 1}"
            )

    # ==============================================
    # Save Conversation Memory (bounded)
    # ==============================================

    chat_history, rolling_summary = add_to_history(
        chat_history,
        rolling_summary,
        question,
        response.content,
        llm
    )