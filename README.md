# 📄 Bajaj Finserv GenAI RAG API

A **Retrieval-Augmented Generation (RAG)** pipeline built with **FastAPI** for querying insurance documents (PDF/DOCX) using embeddings, FAISS vector search, and Groq LLMs.

This system:  
- Extracts & chunks text from uploaded PDFs and DOCX files.  
- Vectorizes content using **SentenceTransformers**.  
- Stores vectors in a **FAISS** index for semantic search.  
- Enhances user queries using LLM rephrasing.  
- Generates precise, context-based answers from documents.  
- Returns **answers with sources**.

---

## 🚀 Features

- **Multi-document support** (PDF & DOCX)  
- **NLTK-based smart chunking** for better retrieval quality  
- **SentenceTransformers embeddings** (`all-MiniLM-L6-v2`)  
- **FAISS** for vector search  
- **Groq Llama 3** for query enhancement & answering  
- **Bearer token authentication**  
- **Health check endpoint**  

---

## 📦 Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/rag-api.git
cd rag-api
```
## Set environment variables in .env file
Create a .env file in the root folder:

```bash
GROQ_API_KEY=your_groq_api_key_here
VALID_TOKEN=optional_custom_token
```
VALID_TOKEN: Bearer token for API authentication (optional, default provided in code)
git clone https://github.com/your-username/rag-api.git
cd rag-api
