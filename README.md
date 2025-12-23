<!-- # Enterprise RAG System - Proof of Concept

A production-quality Retrieval-Augmented Generation (RAG) system using locally hosted LLM via Ollama, FAISS vector database, and FastAPI.

## 🎯 Project Overview

This is a complete, production-ready RAG system that demonstrates enterprise-grade semantic search and question-answering capabilities using fully local resources. The system ingests documents, creates semantic embeddings, stores them in a vector database, and provides grounded answers to user queries using a local LLM.

### Key Features

- **Fully Local**: No external API calls (OpenAI, etc.) - everything runs on your machine
- **Production Architecture**: Modular, maintainable, and scalable design
- **Strict RAG Implementation**: Prevents hallucinations through context-grounded generation
- **RESTful API**: FastAPI endpoints for easy integration
- **Multiple Document Formats**: Supports PDF and TXT files
- **Semantic Search**: Uses sentence transformers for high-quality embeddings
- **FAISS Vector Store**: Fast and efficient similarity search

## 🏗️ System Architecture
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI REST API                         │
│                  (Port 8000, /ingest, /query)               │
└───────────────────────────┬─────────────────────────────────┘
│
┌───────────┴──────────┐
│                      │
┌───────▼──────┐      ┌───────▼──────┐
│  Ingestion   │      │  RAG Pipeline │
│   Pipeline   │      │               │
└───────┬──────┘      └───────┬───────┘
│                     │
│              ┌──────┴─────────┐
│              │                │
┌───────▼──────┐  ┌───▼────┐  ┌────────▼────────┐
│    FAISS     │  │Retriever│  │   Generator     │
│ Vector Store │  │         │  │  (Ollama LLM)   │
└──────────────┘  └─────────┘  └─────────────────┘
│                              │
┌───────▼──────┐              ┌───────▼──────┐
│  Embeddings  │              │ RAG Prompt   │
│(Sentence-    │              │  Template    │
│Transformers) │              │              │
└──────────────┘              └──────────────┘
### Component Flow

1. **Document Ingestion**
   - Loads PDF/TXT files from `/data/sample_docs`
   - Cleans and preprocesses text
   - Chunks documents using recursive strategy (1000 chars, 200 overlap)
   - Generates embeddings using SentenceTransformers
   - Stores in FAISS vector database

2. **Query Processing**
   - User submits question via API
   - System generates query embedding
   - FAISS performs semantic similarity search (top-k retrieval)
   - Retrieved chunks formatted as context
   - Ollama LLM generates grounded answer
   - Response includes answer, sources, and metadata

## 📋 Prerequisites

### System Requirements
- Python 3.9+
- 8GB+ RAM (16GB recommended)
- 10GB+ free disk space

### Software Requirements
- Ollama installed and running
- One of the following LLM models: `llama3`, `mistral`, or `gemma`

## 🚀 Setup Instructions

### 1. Install Ollama

**macOS/Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
Download from [https://ollama.com/download](https://ollama.com/download)

**Verify Installation:**
```bash
ollama --version
```

### 2. Pull LLM Model

Pull one of the supported models:
```bash
# Recommended: Llama 3 (4.7GB)
ollama pull llama3

# Alternative: Mistral (4.1GB)
ollama pull mistral

# Alternative: Gemma (5.2GB)
ollama pull gemma
```

**Start Ollama Server:**
```bash
ollama serve
```

The server will run on `http://localhost:11434` by default.

### 3. Clone and Setup Project
```bash
# Clone repository
git clone <repository-url>
cd enterprise-rag-poc

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Prepare Sample Documents

Create the data directory and add your documents:
```bash
mkdir -p data/sample_docs
```

Add some sample documents to `data/sample_docs/`:

**Example: Create sample_ai.txt**
```bash
cat > data/sample_docs/sample_ai.txt << 'EOF'
Artificial Intelligence (AI) is the simulation of human intelligence by machines. 
Machine Learning is a subset of AI that enables systems to learn from data without explicit programming.
Deep Learning uses neural networks with multiple layers to process complex patterns.
Natural Language Processing (NLP) allows computers to understand and generate human language.
EOF
```

**Example: Create sample_ml.txt**
```bash
cat > data/sample_docs/sample_ml.txt << 'EOF'
Machine Learning algorithms can be categorized into three types:
1. Supervised Learning: Training with labeled data
2. Unsupervised Learning: Finding patterns in unlabeled data
3. Reinforcement Learning: Learning through trial and error with rewards
EOF
```

You can also add PDF files to this directory.

## 🎮 Usage

### Step 1: Run Document Ingestion

Before querying, you need to ingest documents:

**Option A: Using Python Script**
```bash
python ingest/ingest_docs.py
```

**Option B: Using API (Start API first)**
```bash
# Terminal 1: Start API
python api/app.py

# Terminal 2: Call ingest endpoint
curl -X POST "http://localhost:8000/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "data_dir": "./data/sample_docs",
    "chunk_size": 1000,
    "chunk_overlap": 200
  }'
```

Expected output:
```json
{
  "status": "success",
  "message": "Documents ingested successfully",
  "documents_loaded": 2,
  "chunks_created": 5,
  "vectorstore_path": "./data/vectorstore"
}
```

### Step 2: Start the API Server
```bash
python api/app.py
```

The API will be available at:
- **API**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc

### Step 3: Query the System

**Using curl:**
```bash
# Basic query
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is machine learning?",
    "top_k": 4
  }'

# Query with full details
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explain the types of machine learning",
    "top_k": 4,
    "return_context": true,
    "return_retrieved_docs": true
  }'
```

**Using Python requests:**
```python
import requests
import json

url = "http://localhost:8000/query"
payload = {
    "question": "What is artificial intelligence?",
    "top_k": 4
}

response = requests.post(url, json=payload)
result = response.json()

print(f"Question: {result['question']}")
print(f"Answer: {result['answer']}")
print(f"Sources: {', '.join(result['sources'])}")
```

**Using the Interactive Docs:**

1. Open http://localhost:8000/docs
2. Click on `/query` endpoint
3. Click "Try it out"
4. Enter your query and parameters
5. Click "Execute"

### Example Response
```json
{
  "question": "What is machine learning?",
  "answer": "According to sample_ai.txt, Machine Learning is a subset of AI that enables systems to learn from data without explicit programming.",
  "sources": ["sample_ai.txt"],
  "retrieved_count": 4,
  "model": "llama3",
  "status": "success"
}
```

## 🔧 API Endpoints

### Health Check
```bash
GET /health
```
Returns the health status of all system components.

### Document Ingestion
```bash
POST /ingest
Content-Type: application/json

{
  "data_dir": "./data/sample_docs",
  "chunk_size": 1000,
  "chunk_overlap": 200
}
```

### Query System
```bash
POST /query
Content-Type: application/json

{
  "question": "Your question here",
  "top_k": 4,
  "return_context": false,
  "return_retrieved_docs": false
}
```

### Batch Query
```bash
POST /batch-query
Content-Type: application/json

[
  "Question 1?",
  "Question 2?",
  "Question 3?"
]
```

## 📁 Project Structure
enterprise-rag-poc/
│
├── data/
│   ├── sample_docs/          # Input documents (PDF, TXT)
│   └── vectorstore/          # FAISS index (auto-generated)
│
├── ingest/
│   └── ingest_docs.py       # Document ingestion pipeline
│
├── rag/
│   ├── retriever.py         # Semantic retrieval module
│   ├── generator.py         # Answer generation module
│   └── rag_pipeline.py      # Complete RAG orchestration
│
├── api/
│   └── app.py               # FastAPI application
│
├── prompts/
│   └── rag_prompt.txt       # RAG prompt template
│
├── requirements.txt          # Python dependencies
└── README.md                # This file

## 🎯 Configuration

### Ingestion Parameters

- `chunk_size`: Size of text chunks (default: 1000 characters)
- `chunk_overlap`: Overlap between chunks (default: 200 characters)
- `embedding_model`: HuggingFace model (default: `sentence-transformers/all-MiniLM-L6-v2`)

### Query Parameters

- `top_k`: Number of documents to retrieve (default: 4, range: 1-10)
- `temperature`: LLM temperature (default: 0.1 for deterministic answers)
- `llm_model`: Ollama model name (default: `llama3`)

### Customizing the LLM Model

Edit `api/app.py` to change the default model:
```python
rag_pipeline = RAGPipeline(
    llm_model="mistral",  # or "gemma", "llama3"
    temperature=0.1
)
```

## 🧪 Testing

### Test Ingestion
```bash
python ingest/ingest_docs.py
```

### Test Retrieval
```bash
python rag/retriever.py
```

### Test Generation
```bash
python rag/generator.py
```

### Test Complete Pipeline
```bash
python rag/rag_pipeline.py
```

## 🐛 Troubleshooting

### Issue: "Ollama not found" or connection errors

**Solution:**
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama if not running
ollama serve
```

### Issue: "Vector store not found"

**Solution:** Run ingestion first:
```bash
python ingest/ingest_docs.py
```

### Issue: Model not found

**Solution:** Pull the model:
```bash
ollama pull llama3
```

### Issue: Out of memory

**Solution:** 
- Use a smaller model (`mistral` instead of `llama3`)
- Reduce `chunk_size` in ingestion
- Reduce `top_k` in queries

### Issue: Slow responses

**Solution:**
- Ensure Ollama has GPU access if available
- Reduce `top_k` to retrieve fewer documents
- Use a smaller, faster model

## 🔒 Ethical Disclaimer

**IMPORTANT: This is a personal proof-of-concept project.**

- This code is developed independently and is NOT employer-provided code
- This is a learning exercise demonstrating RAG architecture
- No proprietary or confidential information is included
- All components use open-source libraries and local models
- Sample documents should be non-confidential public information

**For Production Use:**
- Implement proper authentication and authorization
- Add rate limiting and input validation
- Use environment variables for configuration
- Add comprehensive logging and monitoring
- Implement proper error handling and recovery
- Consider data privacy and compliance requirements
- Add unit and integration tests

## 📚 Additional Resources

- [LangChain Documentation](https://python.langchain.com/)
- [Ollama Documentation](https://ollama.com/docs)
- [FAISS Documentation](https://faiss.ai/)
- [SentenceTransformers Documentation](https://www.sbert.net/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

## 📝 License

This project is provided as-is for educational purposes.

## 🤝 Contributing

This is a personal PoC, but suggestions and improvements are welcome!

---

**Built with ❤️ using Python, LangChain, Ollama, and FastAPI** -->















# Enterprise RAG System - Proof of Concept (ChromaDB)

A production-quality Retrieval-Augmented Generation (RAG) system using locally hosted LLM via Ollama, ChromaDB vector database, and FastAPI.

## 🎯 Project Overview

This is a complete, production-ready RAG system that demonstrates enterprise-grade semantic search and question-answering capabilities using fully local resources. The system ingests documents, creates semantic embeddings, stores them in ChromaDB, and provides grounded answers to user queries using a local LLM.

### Key Features

- **Fully Local**: No external API calls (OpenAI, etc.) - everything runs on your machine
- **ChromaDB**: Persistent vector storage with efficient similarity search
- **Production Architecture**: Modular, maintainable, and scalable design
- **Strict RAG Implementation**: Prevents hallucinations through context-grounded generation
- **RESTful API**: FastAPI endpoints for easy integration
- **Multiple Document Formats**: Supports PDF and TXT files
- **Semantic Search**: Uses sentence transformers for high-quality embeddings

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI REST API                         │
│                  (Port 8000, /ingest, /query)               │
└───────────────────────────┬─────────────────────────────────┘
                            │
                ┌───────────┴──────────┐
                │                      │
        ┌───────▼──────┐      ┌───────▼──────┐
        │  Ingestion   │      │  RAG Pipeline │
        │   Pipeline   │      │               │
        └───────┬──────┘      └───────┬───────┘
                │                     │
                │              ┌──────┴─────────┐
                │              │                │
        ┌───────▼──────┐  ┌───▼────┐  ┌────────▼────────┐
        │   ChromaDB   │  │Retriever│  │   Generator     │
        │Vector Store  │  │         │  │  (Ollama LLM)   │
        └──────────────┘  └─────────┘  └─────────────────┘
                │                              │
        ┌───────▼──────┐              ┌───────▼──────┐
        │  Embeddings  │              │ RAG Prompt   │
        │(Sentence-    │              │  Template    │
        │Transformers) │              │              │
        └──────────────┘              └──────────────┘
```

### Component Flow

1. **Document Ingestion**
   - Loads PDF/TXT files from `/data/sample_docs`
   - Cleans and preprocesses text
   - Chunks documents using recursive strategy (1000 chars, 200 overlap)
   - Generates embeddings using SentenceTransformers
   - Stores in ChromaDB with automatic persistence

2. **Query Processing**
   - User submits question via API
   - System generates query embedding
   - ChromaDB performs semantic similarity search (top-k retrieval)
   - Retrieved chunks formatted as context
   - Ollama LLM generates grounded answer
   - Response includes answer, sources, and metadata

## 📋 Prerequisites

### System Requirements
- Python 3.9+
- 8GB+ RAM (16GB recommended)
- 10GB+ free disk space

### Software Requirements
- Ollama installed and running
- One of the following LLM models: `llama3`, `mistral`, or `gemma`

## 🚀 Setup Instructions

### 1. Install Ollama

**macOS/Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
Download from [https://ollama.com/download](https://ollama.com/download)

**Verify Installation:**
```bash
ollama --version
```

### 2. Pull LLM Model

Pull one of the supported models:

```bash
# Recommended: Llama 3 (4.7GB)
ollama pull llama3

# Alternative: Mistral (4.1GB)
ollama pull mistral

# Alternative: Gemma (5.2GB)
ollama pull gemma
```

**Start Ollama Server:**
```bash
ollama serve
```

The server will run on `http://localhost:11434` by default.

### 3. Clone and Setup Project

```bash
# Clone repository
git clone <repository-url>
cd enterprise-rag-poc

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Prepare Sample Documents

Create the data directory and add your documents:

```bash
mkdir -p data/sample_docs
```

Add some sample documents to `data/sample_docs/`:

**Example: Create sample_ai.txt**
```bash
cat > data/sample_docs/sample_ai.txt << 'EOF'
Artificial Intelligence (AI) is the simulation of human intelligence by machines. 
Machine Learning is a subset of AI that enables systems to learn from data without explicit programming.
Deep Learning uses neural networks with multiple layers to process complex patterns.
Natural Language Processing (NLP) allows computers to understand and generate human language.
EOF
```

**Example: Create sample_ml.txt**
```bash
cat > data/sample_docs/sample_ml.txt << 'EOF'
Machine Learning algorithms can be categorized into three types:
1. Supervised Learning: Training with labeled data
2. Unsupervised Learning: Finding patterns in unlabeled data
3. Reinforcement Learning: Learning through trial and error with rewards
EOF
```

You can also add PDF files to this directory.

## 🎮 Usage

### Step 1: Run Document Ingestion

Before querying, you need to ingest documents into ChromaDB:

**Option A: Using Python Script**
```bash
python ingest/ingest_docs.py
```

**Option B: Using API (Start API first)**
```bash
# Terminal 1: Start API
python api/app.py

# Terminal 2: Call ingest endpoint
curl -X POST "http://localhost:8000/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "data_dir": "./data/sample_docs",
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "collection_name": "rag_documents"
  }'
```

Expected output:
```json
{
  "status": "success",
  "message": "Documents ingested successfully into ChromaDB",
  "documents_loaded": 2,
  "chunks_created": 5,
  "vectorstore_path": "./data/chroma_db",
  "collection_name": "rag_documents"
}
```

### Step 2: Start the API Server

```bash
python api/app.py
```

The API will be available at:
- **API**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc

### Step 3: Query the System

**Using curl:**

```bash
# Basic query
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is machine learning?",
    "top_k": 4
  }'

# Query with full details
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explain the types of machine learning",
    "top_k": 4,
    "return_context": true,
    "return_retrieved_docs": true
  }'
```

**Using Python requests:**

```python
import requests
import json

url = "http://localhost:8000/query"
payload = {
    "question": "What is artificial intelligence?",
    "top_k": 4
}

response = requests.post(url, json=payload)
result = response.json()

print(f"Question: {result['question']}")
print(f"Answer: {result['answer']}")
print(f"Sources: {', '.join(result['sources'])}")
```

**Using the Interactive Docs:**

1. Open http://localhost:8000/docs
2. Click on `/query` endpoint
3. Click "Try it out"
4. Enter your query and parameters
5. Click "Execute"

### Example Response

```json
{
  "question": "What is machine learning?",
  "answer": "According to sample_ai.txt, Machine Learning is a subset of AI that enables systems to learn from data without explicit programming.",
  "sources": ["sample_ai.txt"],
  "retrieved_count": 4,
  "model": "llama3",
  "status": "success"
}
```

## 🔧 API Endpoints

### Health Check
```bash
GET /health
```
Returns the health status of all system components including ChromaDB.

### Document Ingestion
```bash
POST /ingest
Content-Type: application/json

{
  "data_dir": "./data/sample_docs",
  "chunk_size": 1000,
  "chunk_overlap": 200,
  "collection_name": "rag_documents"
}
```

### Query System
```bash
POST /query
Content-Type: application/json

{
  "question": "Your question here",
  "top_k": 4,
  "return_context": false,
  "return_retrieved_docs": false
}
```

### Batch Query
```bash
POST /batch-query
Content-Type: application/json

[
  "Question 1?",
  "Question 2?",
  "Question 3?"
]
```

## 📁 Project Structure

```
enterprise-rag-poc/
│
├── data/
│   ├── sample_docs/          # Input documents (PDF, TXT)
│   └── chroma_db/            # ChromaDB storage (auto-generated)
│
├── ingest/
│   └── ingest_docs.py       # Document ingestion pipeline
│
├── rag/
│   ├── retriever.py         # Semantic retrieval module
│   ├── generator.py         # Answer generation module
│   └── rag_pipeline.py      # Complete RAG orchestration
│
├── api/
│   └── app.py               # FastAPI application
│
├── prompts/
│   └── rag_prompt.txt       # RAG prompt template
│
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## 🎯 Configuration

### Ingestion Parameters

- `chunk_size`: Size of text chunks (default: 1000 characters)
- `chunk_overlap`: Overlap between chunks (default: 200 characters)
- `collection_name`: ChromaDB collection name (default: "rag_documents")
- `embedding_model`: HuggingFace model (default: `sentence-transformers/all-MiniLM-L6-v2`)

### Query Parameters

- `top_k`: Number of documents to retrieve (default: 4, range: 1-10)
- `temperature`: LLM temperature (default: 0.1 for deterministic answers)
- `llm_model`: Ollama model name (default: `llama3`)

### Customizing the LLM Model

Edit `api/app.py` to change the default model:

```python
rag_pipeline = RAGPipeline(
    llm_model="mistral",  # or "gemma", "llama3"
    temperature=0.1
)
```

## 🧪 Testing

### Test Ingestion
```bash
python ingest/ingest_docs.py
```

### Test Retrieval
```bash
python rag/retriever.py
```

### Test Generation
```bash
python rag/generator.py
```

### Test Complete Pipeline
```bash
python rag/rag_pipeline.py
```

## 🐛 Troubleshooting

### Issue: "Ollama not found" or connection errors

**Solution:**
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama if not running
ollama serve
```

### Issue: "ChromaDB not found"

**Solution:** Run ingestion first:
```bash
python ingest/ingest_docs.py
```

### Issue: Model not found

**Solution:** Pull the model:
```bash
ollama pull llama3
```

### Issue: ChromaDB permission errors

**Solution:** Ensure the data directory is writable:
```bash
chmod -R 755 data/
```

### Issue: Out of memory

**Solution:** 
- Use a smaller model (`mistral` instead of `llama3`)
- Reduce `chunk_size` in ingestion
- Reduce `top_k` in queries

### Issue: Slow responses

**Solution:**
- Ensure Ollama has GPU access if available
- Reduce `top_k` to retrieve fewer documents
- Use a smaller, faster model

## 💡 ChromaDB Advantages

- **Persistent Storage**: Data automatically saved to disk
- **Efficient Queries**: Optimized for semantic similarity search
- **Metadata Filtering**: Support for advanced filtering (can be extended)
- **Easy Scaling**: Can handle millions of vectors
- **No Index Files**: Simpler file structure compared to FAISS

## 🔒 Ethical Disclaimer

**IMPORTANT: This is a personal proof-of-concept project.**

- This code is developed independently and is NOT employer-provided code
- This is a learning exercise demonstrating RAG architecture
- No proprietary or confidential information is included
- All components use open-source libraries and local models
- Sample documents should be non-confidential public information

**For Production Use:**
- Implement proper authentication and authorization
- Add rate limiting and input validation
- Use environment variables for configuration
- Add comprehensive logging and monitoring
- Implement proper error handling and recovery
- Consider data privacy and compliance requirements
- Add unit and integration tests

## 📚 Additional Resources

- [LangChain Documentation](https://python.langchain.com/)
- [Ollama Documentation](https://ollama.com/docs)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [SentenceTransformers Documentation](https://www.sbert.net/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

## 📝 License

This project is provided as-is for educational purposes.

## 🤝 Contributing

This is a personal PoC, but suggestions and improvements are welcome!

---

**Built with ❤️ using Python, LangChain, Ollama, ChromaDB, and FastAPI**