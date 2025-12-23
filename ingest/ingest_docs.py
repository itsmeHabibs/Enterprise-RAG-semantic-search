"""
Document Ingestion Module for Enterprise RAG System
Handles loading, cleaning, chunking, and embedding of documents.
"""

import re
from pathlib import Path
from typing import List, Dict, Any
import logging

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentIngestionPipeline:
    """
    Handles the complete document ingestion pipeline:
    - Loading documents
    - Cleaning & chunking
    - Embedding
    - Chroma vector store creation
    """

    def __init__(
        self,
        data_dir: str = "./data/sample_docs",
        vectorstore_path: str = "./data/vectorstore",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.data_dir = Path(data_dir)
        self.vectorstore_path = Path(vectorstore_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        logger.info(f"Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        logger.info("Document Ingestion Pipeline initialized")

    def clean_text(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s\.\,\!\?\-\:\;\(\)]", "", text)
        text = re.sub(r"\.{2,}", ".", text)
        return text.strip()

    def load_documents(self) -> List[Document]:
        documents: List[Document] = []

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Directory not found: {self.data_dir}")

        for file_path in self.data_dir.rglob("*"):
            if not file_path.is_file():
                continue

            try:
                if file_path.suffix.lower() == ".pdf":
                    logger.info(f"Loading PDF: {file_path.name}")
                    loader = PyPDFLoader(str(file_path))
                    docs = loader.load()

                elif file_path.suffix.lower() == ".txt":
                    logger.info(f"Loading TXT: {file_path.name}")
                    loader = TextLoader(str(file_path), encoding="utf-8")
                    docs = loader.load()

                else:
                    logger.warning(f"Unsupported file format: {file_path.name}")
                    continue

                for doc in docs:
                    doc.metadata["source"] = file_path.name
                    doc.metadata["file_path"] = str(file_path)

                documents.extend(docs)
                logger.info(f"Loaded {len(docs)} document(s) from {file_path.name}")

            except Exception as e:
                logger.error(f"Error loading {file_path.name}: {e}")

        logger.info(f"Total documents loaded: {len(documents)}")
        return documents

    def process_documents(self, documents: List[Document]) -> List[Document]:
        cleaned_docs: List[Document] = []

        for doc in documents:
            doc.page_content = self.clean_text(doc.page_content)
            cleaned_docs.append(doc)

        logger.info(f"Cleaned {len(cleaned_docs)} documents")

        chunks = self.text_splitter.split_documents(cleaned_docs)

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_size"] = len(chunk.page_content)

        logger.info(f"Created {len(chunks)} chunks from documents")
        return chunks

    def create_vectorstore(self, chunks: List[Document]):
        """
        Create and persist Chroma vector store.
        """
        logger.info("Creating embeddings and building Chroma index...")

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=str(self.vectorstore_path),
        )

        vectorstore.persist()

        logger.info(
            f"Chroma index created and persisted with {len(chunks)} vectors"
        )

        return vectorstore

    def save_vectorstore(self, vectorstore: Chroma) -> None:
        if vectorstore:
            vectorstore.persist()
            logger.info(f"Vector store persisted to: {self.vectorstore_path}")

    def run_ingestion(self) -> Dict[str, Any]:
        logger.info("=" * 60)
        logger.info("Starting Document Ingestion Pipeline")
        logger.info("=" * 60)

        try:
            documents = self.load_documents()

            if not documents:
                return {
                    "status": "warning",
                    "message": "No documents found",
                    "documents_loaded": 0,
                    "chunks_created": 0,
                }

            chunks = self.process_documents(documents)
            vectorstore = self.create_vectorstore(chunks)
            self.save_vectorstore(vectorstore)

            logger.info("=" * 60)
            logger.info("Ingestion Pipeline Completed Successfully")
            logger.info("=" * 60)

            return {
                "status": "success",
                "message": "Documents ingested successfully",
                "documents_loaded": len(documents),
                "chunks_created": len(chunks),
                "vectorstore_path": str(self.vectorstore_path),
            }

        except Exception as e:
            logger.error(f"Ingestion pipeline failed: {e}")
            return {
                "status": "error",
                "message": str(e),
                "documents_loaded": 0,
                "chunks_created": 0,
            }


def main():
    pipeline = DocumentIngestionPipeline()
    result = pipeline.run_ingestion()
    print(f"\nIngestion Result: {result}")


if __name__ == "__main__":
    main()
