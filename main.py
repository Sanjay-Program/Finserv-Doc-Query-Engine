import os
import shutil
import json
import uuid
import re
import tempfile
from pathlib import Path
from typing import List, Dict, Any
# --- Core Framework Imports ---
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, status, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# --- Document Processing Imports ---
import pypdf
import docx
from langchain_text_splitters import RecursiveCharacterTextSplitter
import nltk

# --- Vectorization & Retrieval Imports ---
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# --- LLM and API Imports ---
from groq import Groq

# --- Utility Imports ---
import logging

# --- Initial Setup ---
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download NLTK data for sentence tokenization
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('punkt')

# --- Configuration ---
class Config:
    """Centralized configuration for the application."""
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    AUTH_TOKEN = os.getenv("VALID_TOKEN", "ssbakscstobcb3609e845e387e9f7ac988ea36090473eefbe6dae9cfe880c35c6b67d87a7757")
    
    # Models
    EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
    LLM_MODEL = "llama3-8b-8192"
    
    # Chunking
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # Retrieval
    TOP_K_RETRIEVAL = 5

# --- Global Components ---
class GlobalState:
    """Manages global state like models to avoid reloading."""
    embedding_model = None
    groq_client = None

globals = GlobalState()

# --- Pydantic Models for API ---
class SourceItem(BaseModel):
    source: str
    page: int
    content: str
    similarity_score: float

class AnswerItem(BaseModel):
    question: str
    answer: str
    sources: List[SourceItem]

class QueryResponse(BaseModel):
    answers: List[AnswerItem]
    metadata: Dict[str, Any]

# --- Application Lifecycle (Lifespan) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize models on startup."""
    logger.info("Application starting up...")
    
    if not Config.GROQ_API_KEY:
        logger.error("GROQ_API_KEY not found in environment variables.")
        raise RuntimeError("GROQ_API_KEY is not set.")
        
    globals.groq_client = Groq(api_key=Config.GROQ_API_KEY)
    
    logger.info("Initializing Embedding model...")
    globals.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL, cache_folder="/tmp/hf_cache")
    
    logger.info("Models initialized successfully.")
    yield
    logger.info("Application shutting down.")
    # Cleanup if needed

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Bajaj Finserv GenAI RAG API",
    description="A comprehensive RAG pipeline for querying insurance documents.",
    lifespan=lifespan
)

# --- Security ---
bearer_scheme = HTTPBearer(auto_error=False)

def verify_token(credentials: HTTPAuthorizationCredentials = Security(bearer_scheme)):
    """Verify the provided bearer token."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization scheme"
        )
    if credentials.credentials != Config.AUTH_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid token"
        )
    return credentials.credentials

# --- Document Processing Module ---
class DocumentProcessor:
    """Handles text extraction and smart chunking from various document types."""

    @staticmethod
    def extract_text_from_pdf(file_path: str) -> str:
        text_blocks = []
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text_blocks.append(f"[Page {page_num + 1}]\n{page_text}")
        return "\n\n".join(text_blocks)

    @staticmethod
    def extract_text_from_docx(file_path: str) -> str:
        doc = docx.Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])

    @staticmethod
    def smart_chunk(text: str, source_file: str) -> List[Dict[str, Any]]:
        """Intelligently chunks text while preserving sentence boundaries."""
        text = re.sub(r'\s+', ' ', text).strip()
        sentences = nltk.sent_tokenize(text)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) > Config.CHUNK_SIZE and current_chunk:
                chunks.append(current_chunk.strip())
                # Overlap logic
                overlap_text = " ".join(current_chunk.split()[-Config.CHUNK_OVERLAP//5:])
                current_chunk = overlap_text + " " + sentence
            else:
                current_chunk += " " + sentence
        
        if current_chunk:
            chunks.append(current_chunk.strip())
            
        # Format for downstream use
        page_pattern = re.compile(r'\[Page (\d+)\]')
        processed_chunks = []
        current_page = 1
        for chunk_content in chunks:
            match = page_pattern.search(chunk_content)
            if match:
                current_page = int(match.group(1))
            
            clean_chunk = page_pattern.sub('', chunk_content).strip()
            if clean_chunk:
                processed_chunks.append({
                    "content": clean_chunk,
                    "metadata": {"page_number": current_page, "source_file": source_file}
                })
        return processed_chunks

    @classmethod
    def process(cls, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Process a single document file."""
        ext = Path(filename).suffix.lower()
        full_text = ""
        if ext == ".pdf":
            full_text = cls.extract_text_from_pdf(file_path)
        elif ext == ".docx":
            full_text = cls.extract_text_from_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")
            
        if not full_text.strip():
            return []
            
        return cls.smart_chunk(full_text, filename)

# --- RAG Core Module ---
class RAGSystem:
    """Manages vectorization, storage, and retrieval."""

    @staticmethod
    def vectorize(chunks: List[Dict[str, Any]]):
        """Create FAISS index from document chunks."""
        chunk_contents = [chunk['content'] for chunk in chunks]
        if not chunk_contents:
            return None, []
            
        embeddings = globals.embedding_model.encode(chunk_contents, show_progress_bar=False)
        embeddings = np.array(embeddings).astype('float32')
        
        # Normalize for cosine similarity (using Inner Product)
        faiss.normalize_L2(embeddings)
        
        embedding_dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(embedding_dim)
        index.add(embeddings)
        
        return index, chunks

    @staticmethod
    def search(index: faiss.Index, metadata: List[Dict[str, Any]], query: str, k: int) -> List[Dict[str, Any]]:
        """Search the FAISS index for relevant chunks."""
        if index.ntotal == 0:
            return []
            
        query_embedding = globals.embedding_model.encode([query]).astype("float32")
        faiss.normalize_L2(query_embedding)
        
        distances, indices = index.search(query_embedding, min(k, index.ntotal))
        
        results = []
        for i, idx in enumerate(indices[0]):
            if 0 <= idx < len(metadata):
                chunk = metadata[idx]
                results.append({
                    "source": chunk['metadata']['source_file'],
                    "page": chunk['metadata']['page_number'],
                    "content": chunk['content'],
                    "similarity_score": float(distances[0][i])
                })
        
        # Filter by a reasonable similarity threshold
        return [res for res in results if res['similarity_score'] > 0.3]

# --- LLM Query Module ---
class LLMProcessor:
    """Handles all interactions with the Groq LLM."""

    @staticmethod
    async def enhance_query(raw_query: str) -> str:
        """Use LLM to rephrase a query for better retrieval."""
        prompt = f"""You are a query optimization expert for a document retrieval system in the insurance domain.
Rephrase the following user query to be more effective for semantic search. Focus on keywords and intent.
Original Query: "{raw_query}"
Optimized Query:"""
        try:
            response = globals.groq_client.chat.completions.create(
                model=Config.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1, max_tokens=100
            )
            return response.choices[0].message.content.strip()
        except Exception:
            logger.warning(f"Query enhancement failed for: {raw_query}. Falling back to original.")
            return raw_query

    @staticmethod
    async def get_answer(query: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Generate a final answer based on the retrieved context."""
        if not context_chunks:
            return "I could not find an answer in the provided documents."

        context_text = "\n\n---\n\n".join(
            [f"Source: {chunk['source']}, Page: {chunk['page']}\nContent: {chunk['content']}" for chunk in context_chunks]
        )
        
        prompt = f"""You are an expert insurance policy analyst. Your task is to answer the user's question based ONLY on the provided context from policy documents.
Be precise and cite details from the context. If the information is not available, state that clearly.

--- CONTEXT ---
{context_text}
--- END CONTEXT ---

QUESTION: "{query}"

ANSWER:"""
        
        try:
            response = globals.groq_client.chat.completions.create(
                model=Config.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2, max_tokens=1024
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Error getting answer from LLM: {str(e)}")
            return "There was an error generating the final answer."

# --- Main API Endpoint ---
@app.post("/api/v1/hackrx/run", response_model=QueryResponse)
async def hackrx_run_api(
    files: List[UploadFile] = File(...),
    input_data: str = Form(...),
    token: str = Depends(verify_token)
):
    """The main endpoint to process documents and answer questions."""
    temp_dir = tempfile.mkdtemp()
    
    try:
        # 1. Parse Input
        try:
            input_json = json.loads(input_data)
            questions = input_json.get("questions", [])
            if not isinstance(questions, list) or not questions:
                raise HTTPException(status_code=422, detail="Input JSON must contain a non-empty list of questions.")
        except json.JSONDecodeError:
            raise HTTPException(status_code=422, detail="Invalid JSON format in input_data.")
            
        # 2. Process Uploaded Files
        all_chunks = []
        processed_files = []
        for file in files:
            file_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{file.filename}")
            with open(file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            
            try:
                chunks = DocumentProcessor.process(file_path, file.filename)
                if chunks:
                    all_chunks.extend(chunks)
                    processed_files.append(file.filename)
            except Exception as e:
                logger.error(f"Failed to process file {file.filename}: {e}")

        if not all_chunks:
            raise HTTPException(status_code=400, detail="No text could be extracted from the provided documents.")
            
        # 3. Vectorize and Create RAG System
        faiss_index, metadata_chunks = RAGSystem.vectorize(all_chunks)
        if faiss_index is None:
            raise HTTPException(status_code=500, detail="Failed to create vector index from documents.")

        # 4. Process Each Question
        final_answers = []
        for q in questions:
            # Enhance query for better retrieval
            enhanced_query = await LLMProcessor.enhance_query(q)
            
            # Retrieve relevant chunks
            retrieved_chunks = RAGSystem.search(faiss_index, metadata_chunks, enhanced_query, k=Config.TOP_K_RETRIEVAL)
            
            # Generate final answer
            answer_text = await LLMProcessor.get_answer(q, retrieved_chunks)
            
            # Format sources for the response
            sources = [SourceItem(**chunk) for chunk in retrieved_chunks]
            
            final_answers.append(AnswerItem(question=q, answer=answer_text, sources=sources))

        return QueryResponse(
            answers=final_answers,
            metadata={
                "documents_processed": processed_files,
                "total_chunks_generated": len(all_chunks),
                "llm_model": Config.LLM_MODEL,
                "embedding_model": Config.EMBEDDING_MODEL
            }
        )

    except Exception as e:
        logger.exception("An unexpected error occurred in the main API endpoint.")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {str(e)}")
        
    finally:
        # 5. Cleanup
        shutil.rmtree(temp_dir)

# --- Health Check ---
@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "groq_client_initialized": globals.groq_client is not None, "embedding_model_initialized": globals.embedding_model is not None}

# To run this application:
# 1. Install all dependencies: pip install "fastapi[all]" "python-dotenv" "pypdf" "python-docx" "nltk" "faiss-cpu" "sentence-transformers" "groq"
# 2. Create a .env file with your GROQ_API_KEY.
# 3. Run with uvicorn: uvicorn main:app --reload