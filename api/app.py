# """
# FastAPI Application for Enterprise RAG System
# Provides REST API endpoints for ingestion and querying.
# """

# import logging
# from typing import Optional, List
# from contextlib import asynccontextmanager

# from fastapi import FastAPI, HTTPException, status
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel, Field

# from ingest.ingest_docs import DocumentIngestionPipeline
# from rag.rag_pipeline import RAGPipeline

# # Configure logging
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
# )
# logger = logging.getLogger(__name__)

# # Global pipeline instance
# rag_pipeline = None


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """
#     Lifespan context manager for startup and shutdown events.
#     """
#     global rag_pipeline
    
#     # Startup: Initialize RAG pipeline
#     logger.info("Starting up Enterprise RAG API...")
#     try:
#         rag_pipeline = RAGPipeline(
#             vectorstore_path="./data/vectorstore",
#             embedding_model="sentence-transformers/all-MiniLM-L6-v2",
#             llm_model="llama3",
#             ollama_base_url="http://localhost:11434",
#             top_k=4,
#             temperature=0.1
#         )
#         logger.info("RAG Pipeline initialized successfully")
#     except Exception as e:
#         logger.error(f"Failed to initialize RAG pipeline: {str(e)}")
#         logger.warning("API will start but queries will fail until ingestion is complete")
    
#     yield
    
#     # Shutdown
#     logger.info("Shutting down Enterprise RAG API...")


# # Initialize FastAPI app
# app = FastAPI(
#     title="Enterprise RAG System API",
#     description="Production-quality RAG system with local LLM (Ollama) and FAISS",
#     version="1.0.0",
#     lifespan=lifespan
# )

# # Add CORS middleware
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )


# # ============================================================================
# # Request/Response Models
# # ============================================================================

# class IngestRequest(BaseModel):
#     """Request model for document ingestion."""
#     data_dir: Optional[str] = Field(
#         default="./data/sample_docs",
#         description="Directory containing documents to ingest"
#     )
#     chunk_size: Optional[int] = Field(
#         default=1000,
#         description="Size of text chunks in characters"
#     )
#     chunk_overlap: Optional[int] = Field(
#         default=200,
#         description="Overlap between consecutive chunks"
#     )


# class IngestResponse(BaseModel):
#     """Response model for document ingestion."""
#     status: str
#     message: str
#     documents_loaded: int
#     chunks_created: int
#     vectorstore_path: Optional[str] = None


# class QueryRequest(BaseModel):
#     """Request model for RAG queries."""
#     question: str = Field(
#         ...,
#         description="User question to answer",
#         min_length=1,
#         max_length=500
#     )
#     top_k: Optional[int] = Field(
#         default=4,
#         description="Number of documents to retrieve",
#         ge=1,
#         le=10
#     )
#     return_context: Optional[bool] = Field(
#         default=False,
#         description="Include formatted context in response"
#     )
#     return_retrieved_docs: Optional[bool] = Field(
#         default=False,
#         description="Include retrieved documents in response"
#     )


# class QueryResponse(BaseModel):
#     """Response model for RAG queries."""
#     question: str
#     answer: str
#     sources: List[str]
#     retrieved_count: int
#     model: Optional[str] = None
#     status: str
#     context: Optional[str] = None
#     retrieved_documents: Optional[List[dict]] = None
#     error: Optional[str] = None


# class HealthResponse(BaseModel):
#     """Response model for health check."""
#     status: str
#     components: dict
#     message: str


# # ============================================================================
# # API Endpoints
# # ============================================================================

# @app.get("/", tags=["Root"])
# async def root():
#     """Root endpoint with API information."""
#     return {
#         "name": "Enterprise RAG System API",
#         "version": "1.0.0",
#         "description": "Semantic search with local LLM (Ollama) and FAISS",
#         "endpoints": {
#             "health": "/health",
#             "ingest": "POST /ingest",
#             "query": "POST /query"
#         },
#         "documentation": "/docs"
#     }


# @app.get("/health", response_model=HealthResponse, tags=["Health"])
# async def health_check():
#     """
#     Check the health status of all RAG components.
    
#     Returns:
#         Health status of retriever, generator, and overall system
#     """
#     global rag_pipeline
    
#     if not rag_pipeline:
#         return HealthResponse(
#             status="unhealthy",
#             components={
#                 "retriever": "not_initialized",
#                 "generator": "not_initialized",
#                 "overall": "not_initialized"
#             },
#             message="RAG pipeline not initialized. Please run ingestion first."
#         )
    
#     try:
#         health_status = rag_pipeline.health_check()
        
#         overall_status = "healthy" if health_status["overall"] == "healthy" else "degraded"
        
#         return HealthResponse(
#             status=overall_status,
#             components=health_status,
#             message="System operational" if overall_status == "healthy" else "System degraded"
#         )
    
#     except Exception as e:
#         logger.error(f"Health check failed: {str(e)}")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Health check failed: {str(e)}"
#         )


# @app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
# async def ingest_documents(request: IngestRequest):
#     """
#     Ingest documents from the specified directory.
    
#     Loads PDFs and TXT files, chunks them, generates embeddings,
#     and stores them in a FAISS vector database.
    
#     Args:
#         request: IngestRequest with configuration parameters
        
#     Returns:
#         IngestResponse with ingestion statistics
#     """
#     global rag_pipeline
    
#     logger.info(f"Ingestion request received for directory: {request.data_dir}")
    
#     try:
#         # Initialize ingestion pipeline
#         ingestion_pipeline = DocumentIngestionPipeline(
#             data_dir=request.data_dir,
#             vectorstore_path="./data/vectorstore",
#             chunk_size=request.chunk_size,
#             chunk_overlap=request.chunk_overlap
#         )
        
#         # Run ingestion
#         result = ingestion_pipeline.run_ingestion()
        
#         # Reinitialize RAG pipeline with new data
#         if result["status"] == "success":
#             logger.info("Reinitializing RAG pipeline with new data...")
#             rag_pipeline = RAGPipeline(
#                 vectorstore_path="./data/vectorstore",
#                 embedding_model="sentence-transformers/all-MiniLM-L6-v2",
#                 llm_model="llama3",
#                 ollama_base_url="http://localhost:11434",
#                 top_k=4,
#                 temperature=0.1
#             )
#             logger.info("RAG pipeline reinitialized")
        
#         return IngestResponse(**result)
    
#     except FileNotFoundError as e:
#         logger.error(f"Directory not found: {str(e)}")
#         raise HTTPException(
#             status_code=status.HTTP_404_NOT_FOUND,
#             detail=f"Directory not found: {str(e)}"
#         )
    
#     except Exception as e:
#         logger.error(f"Ingestion failed: {str(e)}")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Ingestion failed: {str(e)}"
#         )


# @app.post("/query", response_model=QueryResponse, tags=["Query"])
# async def query_rag(request: QueryRequest):
#     """
#     Query the RAG system with a question.
    
#     Retrieves relevant documents and generates a grounded answer
#     using the local LLM (Ollama).
    
#     Args:
#         request: QueryRequest with question and parameters
        
#     Returns:
#         QueryResponse with answer, sources, and metadata
#     """
#     global rag_pipeline
    
#     if not rag_pipeline:
#         logger.error("RAG pipeline not initialized")
#         raise HTTPException(
#             status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
#             detail="RAG pipeline not initialized. Please run /ingest first."
#         )
    
#     logger.info(f"Query request received: '{request.question[:50]}...'")
    
#     try:
#         # Execute query
#         result = rag_pipeline.query(
#             question=request.question,
#             top_k=request.top_k,
#             return_context=request.return_context,
#             return_retrieved_docs=request.return_retrieved_docs
#         )
        
#         return QueryResponse(**result)
    
#     except Exception as e:
#         logger.error(f"Query failed: {str(e)}")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Query processing failed: {str(e)}"
#         )


# @app.post("/batch-query", tags=["Query"])
# async def batch_query_rag(questions: List[str]):
#     """
#     Process multiple queries in batch.
    
#     Args:
#         questions: List of question strings
        
#     Returns:
#         List of QueryResponse objects
#     """
#     global rag_pipeline
    
#     if not rag_pipeline:
#         raise HTTPException(
#             status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
#             detail="RAG pipeline not initialized. Please run /ingest first."
#         )
    
#     logger.info(f"Batch query request received with {len(questions)} questions")
    
#     try:
#         results = rag_pipeline.batch_query(questions)
#         return results
    
#     except Exception as e:
#         logger.error(f"Batch query failed: {str(e)}")
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Batch query processing failed: {str(e)}"
#         )


# # ============================================================================
# # Main Entry Point
# # ============================================================================

# if __name__ == "__main__":
#     import uvicorn
    
#     uvicorn.run(
#         "app:app",
#         host="0.0.0.0",
#         port=8000,
#         reload=True,
#         log_level="info"
#     )

"""
FastAPI Application for Enterprise RAG System
Provides REST API endpoints for ingestion and querying.
"""

import logging
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ingest.ingest_docs import DocumentIngestionPipeline
from rag.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global pipeline instance
rag_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    """
    global rag_pipeline
    
    # Startup: Initialize RAG pipeline
    logger.info("Starting up Enterprise RAG API...")
    try:
        rag_pipeline = RAGPipeline(
            vectorstore_path="./data/vectorstore",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            llm_model="llama3",
            ollama_base_url="http://localhost:11434",
            top_k=4,
            temperature=0.1
        )
        logger.info("RAG Pipeline initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize RAG pipeline: {str(e)}")
        logger.warning("API will start but queries will fail until ingestion is complete")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Enterprise RAG API...")


# Initialize FastAPI app
app = FastAPI(
    title="Enterprise RAG System API",
    description="Production-quality RAG system with local LLM (Ollama) and FAISS",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Request/Response Models
# ============================================================================

class IngestRequest(BaseModel):
    """Request model for document ingestion."""
    data_dir: Optional[str] = Field(
        default="./data/sample_docs",
        description="Directory containing documents to ingest"
    )
    chunk_size: Optional[int] = Field(
        default=1000,
        description="Size of text chunks in characters"
    )
    chunk_overlap: Optional[int] = Field(
        default=200,
        description="Overlap between consecutive chunks"
    )


class IngestResponse(BaseModel):
    """Response model for document ingestion."""
    status: str
    message: str
    documents_loaded: int
    chunks_created: int
    vectorstore_path: Optional[str] = None


class QueryRequest(BaseModel):
    """Request model for RAG queries."""
    question: str = Field(
        ...,
        description="User question to answer",
        min_length=1,
        max_length=500
    )
    top_k: Optional[int] = Field(
        default=4,
        description="Number of documents to retrieve",
        ge=1,
        le=10
    )
    return_context: Optional[bool] = Field(
        default=False,
        description="Include formatted context in response"
    )
    return_retrieved_docs: Optional[bool] = Field(
        default=False,
        description="Include retrieved documents in response"
    )


class QueryResponse(BaseModel):
    """Response model for RAG queries."""
    question: str
    answer: str
    sources: List[str]
    retrieved_count: int
    model: Optional[str] = None
    status: str
    context: Optional[str] = None
    retrieved_documents: Optional[List[dict]] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    components: dict
    message: str


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Enterprise RAG System API",
        "version": "1.0.0",
        "description": "Semantic search with local LLM (Ollama) and FAISS",
        "endpoints": {
            "health": "/health",
            "ingest": "POST /ingest",
            "query": "POST /query"
        },
        "documentation": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Check the health status of all RAG components.
    
    Returns:
        Health status of retriever, generator, and overall system
    """
    global rag_pipeline
    
    if not rag_pipeline:
        return HealthResponse(
            status="unhealthy",
            components={
                "retriever": "not_initialized",
                "generator": "not_initialized",
                "overall": "not_initialized"
            },
            message="RAG pipeline not initialized. Please run ingestion first."
        )
    
    try:
        health_status = rag_pipeline.health_check()
        
        overall_status = "healthy" if health_status["overall"] == "healthy" else "degraded"
        
        return HealthResponse(
            status=overall_status,
            components=health_status,
            message="System operational" if overall_status == "healthy" else "System degraded"
        )
    
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Health check failed: {str(e)}"
        )


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_documents(request: IngestRequest):
    """
    Ingest documents from the specified directory.
    
    Loads PDFs and TXT files, chunks them, generates embeddings,
    and stores them in a FAISS vector database.
    
    Args:
        request: IngestRequest with configuration parameters
        
    Returns:
        IngestResponse with ingestion statistics
    """
    global rag_pipeline
    
    logger.info(f"Ingestion request received for directory: {request.data_dir}")
    
    try:
        # Initialize ingestion pipeline
        ingestion_pipeline = DocumentIngestionPipeline(
            data_dir=request.data_dir,
            vectorstore_path="./data/vectorstore",
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap
        )
        
        # Run ingestion
        result = ingestion_pipeline.run_ingestion()
        
        # Reinitialize RAG pipeline with new data
        if result["status"] == "success":
            logger.info("Reinitializing RAG pipeline with new data...")
            rag_pipeline = RAGPipeline(
                vectorstore_path="./data/vectorstore",
                embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                llm_model="llama3",
                ollama_base_url="http://localhost:11434",
                top_k=4,
                temperature=0.1
            )
            logger.info("RAG pipeline reinitialized")
        
        return IngestResponse(**result)
    
    except FileNotFoundError as e:
        logger.error(f"Directory not found: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Directory not found: {str(e)}"
        )
    
    except Exception as e:
        logger.error(f"Ingestion failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}"
        )


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_rag(request: QueryRequest):
    """
    Query the RAG system with a question.
    
    Retrieves relevant documents and generates a grounded answer
    using the local LLM (Ollama).
    
    Args:
        request: QueryRequest with question and parameters
        
    Returns:
        QueryResponse with answer, sources, and metadata
    """
    global rag_pipeline
    
    if not rag_pipeline:
        logger.error("RAG pipeline not initialized")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG pipeline not initialized. Please run /ingest first."
        )
    
    logger.info(f"Query request received: '{request.question[:50]}...'")
    
    try:
        # Execute query
        result = rag_pipeline.query(
            question=request.question,
            top_k=request.top_k,
            return_context=request.return_context,
            return_retrieved_docs=request.return_retrieved_docs
        )
        
        return QueryResponse(**result)
    
    except Exception as e:
        logger.error(f"Query failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed: {str(e)}"
        )


@app.post("/batch-query", tags=["Query"])
async def batch_query_rag(questions: List[str]):
    """
    Process multiple queries in batch.
    
    Args:
        questions: List of question strings
        
    Returns:
        List of QueryResponse objects
    """
    global rag_pipeline
    
    if not rag_pipeline:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG pipeline not initialized. Please run /ingest first."
        )
    
    logger.info(f"Batch query request received with {len(questions)} questions")
    
    try:
        results = rag_pipeline.batch_query(questions)
        return results
    
    except Exception as e:
        logger.error(f"Batch query failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch query processing failed: {str(e)}"
        )


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )