A Retrieval-Augmented Generation (RAG) chatbot that answers questions about PDF documents using a hybrid retrieval pipeline.

Features:
- PDF document loading and chunking
- OpenAI embeddings with FAISS vector search
- BM25 keyword retrieval
- Hybrid retrieval (semantic + keyword)
- Multi-query expansion
- CrossEncoder reranking
- Query rewriting for follow-up questions
- Bounded conversation memory with rolling summaries
- Page-level source citations