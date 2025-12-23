"""
Retrieval Module for Enterprise RAG System
Handles semantic similarity search and context retrieval.
"""

import logging
from typing import List, Dict, Any
from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentRetriever:
    """
    Handles semantic search and retrieval from Chroma vector store.
    Provides configurable top-k retrieval with metadata.
    """

    def __init__(
        self,
        vectorstore_path: str = "./data/vectorstore",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        top_k: int = 4,
    ):
        self.vectorstore_path = Path(vectorstore_path)
        self.top_k = top_k
        self.vectorstore = None

        # Initialize embeddings (must match ingestion)
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self._load_vectorstore()

    def _load_vectorstore(self) -> None:
        """Load persisted Chroma vector store from disk."""
        try:
            if not self.vectorstore_path.exists():
                raise FileNotFoundError(
                    f"Vector store not found at: {self.vectorstore_path}. "
                    "Please run ingestion first."
                )

            logger.info(f"Loading vector store from: {self.vectorstore_path}")

            self.vectorstore = Chroma(
                persist_directory=str(self.vectorstore_path),
                embedding_function=self.embeddings,
            )

            logger.info("Vector store loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load vector store: {str(e)}")
            raise

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic similarity search and retrieve relevant documents.
        """
        if self.vectorstore is None:
            raise RuntimeError("Vector store not initialized")

        k = top_k or self.top_k
        logger.info(f"Retrieving top-{k} documents for query: '{query[:50]}...'")

        results = self.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
        )

        retrieved_docs: List[Dict[str, Any]] = []

        for i, (doc, score) in enumerate(results):
            if score_threshold is not None and score > score_threshold:
                continue

            retrieved_docs.append(
                {
                    "rank": i + 1,
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity_score": float(score),
                    "source": doc.metadata.get("source", "unknown"),
                    "chunk_id": doc.metadata.get("chunk_id", -1),
                }
            )

        logger.info(f"Retrieved {len(retrieved_docs)} documents")
        return retrieved_docs

    def retrieve_documents_only(
        self, query: str, top_k: int | None = None
    ) -> List[Document]:
        """Return raw LangChain Document objects."""
        k = top_k or self.top_k
        return self.vectorstore.similarity_search(query=query, k=k)

    def get_retriever(self, search_kwargs: Dict[str, Any] | None = None):
        """Return LangChain-compatible retriever."""
        return self.vectorstore.as_retriever(
            search_kwargs=search_kwargs or {"k": self.top_k}
        )

    def format_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Format retrieved documents into a context string."""
        if not retrieved_docs:
            return "No relevant documents found."

        context_blocks = []
        for doc in retrieved_docs:
            context_blocks.append(
                f"[Document {doc['rank']} - Source: {doc['source']}]\n"
                f"{doc['content']}\n"
            )

        return "\n".join(context_blocks)


def main():
    """Standalone test."""
    retriever = DocumentRetriever()
    results = retriever.retrieve("What is machine learning?")

    for doc in results:
        print(f"\nRank: {doc['rank']}")
        print(f"Source: {doc['source']}")
        print(f"Score: {doc['similarity_score']:.4f}")
        print(doc["content"][:200])


if __name__ == "__main__":
    main()
