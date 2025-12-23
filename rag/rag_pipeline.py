"""
RAG Pipeline Module for Enterprise RAG System
Orchestrates retrieval and generation components.
"""

import logging
from typing import Dict, Any, Optional

from rag.retriever import DocumentRetriever
from rag.generator import AnswerGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Complete RAG pipeline that orchestrates document retrieval
    and answer generation with strict grounding.
    """
    
    def __init__(
        self,
        vectorstore_path: str = "./data/vectorstore",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "llama3",
        ollama_base_url: str = "http://localhost:11434",
        top_k: int = 4,
        temperature: float = 0.1,
        prompt_template_path: str = "./prompts/rag_prompt.txt"
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            vectorstore_path: Path to FAISS index
            embedding_model: HuggingFace embedding model
            llm_model: Ollama model name
            ollama_base_url: Ollama server URL
            top_k: Number of documents to retrieve
            temperature: LLM temperature
            prompt_template_path: Path to RAG prompt template
        """
        logger.info("Initializing RAG Pipeline")
        
        # Initialize retriever
        try:
            self.retriever = DocumentRetriever(
                vectorstore_path=vectorstore_path,
                embedding_model=embedding_model,
                top_k=top_k
            )
            logger.info("Retriever initialized")
        except Exception as e:
            logger.error(f"Failed to initialize retriever: {str(e)}")
            raise
        
        # Initialize generator
        try:
            self.generator = AnswerGenerator(
                model_name=llm_model,
                base_url=ollama_base_url,
                temperature=temperature,
                prompt_template_path=prompt_template_path
            )
            logger.info("Generator initialized")
        except Exception as e:
            logger.error(f"Failed to initialize generator: {str(e)}")
            raise
        
        self.top_k = top_k
        logger.info("RAG Pipeline ready")
    
    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        return_context: bool = False,
        return_retrieved_docs: bool = False
    ) -> Dict[str, Any]:
        """
        Execute the complete RAG pipeline for a query.
        
        Args:
            question: User question
            top_k: Override default number of documents to retrieve
            return_context: Include formatted context in response
            return_retrieved_docs: Include retrieved documents in response
            
        Returns:
            Dictionary with answer, sources, and optional metadata
        """
        logger.info("=" * 80)
        logger.info(f"Processing Query: {question}")
        logger.info("=" * 80)
        
        k = top_k if top_k else self.top_k
        
        try:
            # Step 1: Retrieve relevant documents
            logger.info(f"Step 1: Retrieving top-{k} relevant documents...")
            retrieved_docs = self.retriever.retrieve(question, top_k=k)
            
            if not retrieved_docs:
                logger.warning("No documents retrieved")
                return {
                    "question": question,
                    "answer": "I don't have enough information in the provided documents.",
                    "sources": [],
                    "retrieved_count": 0,
                    "status": "no_documents_found"
                }
            
            # Step 2: Format context from retrieved documents
            logger.info("Step 2: Formatting context...")
            context = self.retriever.format_context(retrieved_docs)
            
            # Step 3: Generate answer
            logger.info("Step 3: Generating answer...")
            generation_result = self.generator.generate_answer(
                question=question,
                context=context,
                include_sources=True
            )
            
            # Step 4: Compile response
            response = {
                "question": question,
                "answer": generation_result["answer"],
                "sources": generation_result["sources"],
                "retrieved_count": len(retrieved_docs),
                "model": generation_result["model"],
                "status": "success"
            }
            
            # Add optional fields
            if return_context:
                response["context"] = context
            
            if return_retrieved_docs:
                response["retrieved_documents"] = retrieved_docs
            
            logger.info("Query processing completed successfully")
            logger.info("=" * 80)
            
            return response
            
        except Exception as e:
            logger.error(f"Query processing failed: {str(e)}")
            return {
                "question": question,
                "answer": "An error occurred while processing your query.",
                "sources": [],
                "retrieved_count": 0,
                "status": "error",
                "error": str(e)
            }
    
    def batch_query(self, questions: list) -> list:
        """
        Process multiple queries in batch.
        
        Args:
            questions: List of question strings
            
        Returns:
            List of response dictionaries
        """
        logger.info(f"Processing batch of {len(questions)} queries")
        
        results = []
        for i, question in enumerate(questions, 1):
            logger.info(f"Processing query {i}/{len(questions)}")
            result = self.query(question)
            results.append(result)
        
        logger.info("Batch processing completed")
        return results
    
    def health_check(self) -> Dict[str, Any]:
        """
        Check if all pipeline components are working.
        
        Returns:
            Dictionary with component status
        """
        status = {
            "retriever": "unknown",
            "generator": "unknown",
            "overall": "unknown"
        }
        
        try:
            # Check retriever
            test_docs = self.retriever.retrieve("test", top_k=1)
            status["retriever"] = "operational" if test_docs else "no_data"
        except Exception as e:
            status["retriever"] = f"error: {str(e)}"
        
        try:
            # Check generator
            test_result = self.generator.generate_answer(
                "test",
                "test context"
            )
            status["generator"] = "operational" if test_result["answer"] else "error"
        except Exception as e:
            status["generator"] = f"error: {str(e)}"
        
        # Overall status
        if status["retriever"] == "operational" and status["generator"] == "operational":
            status["overall"] = "healthy"
        else:
            status["overall"] = "degraded"
        
        return status


def main():
    """Main entry point for testing the pipeline."""
    try:
        # Initialize pipeline
        pipeline = RAGPipeline()
        
        # Health check
        health = pipeline.health_check()
        print("\nHealth Check:")
        for component, status in health.items():
            print(f"  {component}: {status}")
        
        # Test query
        print("\n" + "=" * 80)
        test_question = "What is machine learning?"
        result = pipeline.query(
            question=test_question,
            return_retrieved_docs=True
        )
        
        print(f"\nQuestion: {result['question']}")
        print(f"\nAnswer: {result['answer']}")
        print(f"\nSources: {', '.join(result['sources']) if result['sources'] else 'None'}")
        print(f"Documents Retrieved: {result['retrieved_count']}")
        print(f"Status: {result['status']}")
        
        if result.get('retrieved_documents'):
            print("\nRetrieved Documents:")
            for doc in result['retrieved_documents']:
                print(f"  - Rank {doc['rank']}: {doc['source']} (score: {doc['similarity_score']:.4f})")
        
    except Exception as e:
        print(f"Error: {str(e)}")


if __name__ == "__main__":
    main()