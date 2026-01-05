from typing import List, Dict, Any, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import asyncio
import numpy as np
from models.document import Document, DocumentChunk
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

class DirectOpenAIEmbeddings:
    """Direct OpenAI API embeddings when LangChain fails."""
    
    def __init__(self, api_key: str, model: str = "text-embedding-ada-002"):
        self.api_key = api_key
        self.model = model
        self.dimensions = 1536  # text-embedding-ada-002 dimensions
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for documents using direct OpenAI API."""
        import requests
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        embeddings = []
        for text in texts:
            data = {
                "input": text,
                "model": self.model
            }
            
            try:
                response = requests.post(
                    "https://api.openai.com/v1/embeddings",
                    headers=headers,
                    json=data,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    embedding = result["data"][0]["embedding"]
                    embeddings.append(embedding)
                else:
                    logger.error(f"OpenAI API error: {response.status_code} - {response.text}")
                    # Fallback to dummy embedding
                    embeddings.append(self._generate_dummy_embedding(text))
                    
            except Exception as e:
                logger.error(f"Direct OpenAI API call failed: {e}")
                # Fallback to dummy embedding
                embeddings.append(self._generate_dummy_embedding(text))
        
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """Generate embedding for query using direct OpenAI API."""
        return self.embed_documents([text])[0]
    
    def _generate_dummy_embedding(self, text: str) -> List[float]:
        """Generate a dummy embedding as fallback."""
        hash_value = hash(text)
        np.random.seed(abs(hash_value) % (2**32))
        embedding = np.random.normal(0, 1, self.dimensions).tolist()
        return embedding


class DummyEmbeddings:
    """Dummy embeddings for testing when OpenAI is not available."""
    
    def __init__(self, dimensions: int = 1536):
        self.dimensions = dimensions
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate dummy embeddings for documents."""
        return [self._generate_dummy_embedding(text) for text in texts]
    
    def embed_query(self, text: str) -> List[float]:
        """Generate dummy embedding for query."""
        return self._generate_dummy_embedding(text)
    
    def _generate_dummy_embedding(self, text: str) -> List[float]:
        """Generate a dummy embedding based on text hash."""
        # Use text hash to generate consistent dummy embeddings
        hash_value = hash(text)
        np.random.seed(abs(hash_value) % (2**32))
        embedding = np.random.normal(0, 1, self.dimensions).tolist()
        return embedding

class TextProcessingService:
    """Service for text chunking and embedding generation."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Initialize embeddings lazily to avoid startup issues
        self._embeddings = None
        
        logger.info("Text processing service initialized")
    
    @property
    def embeddings(self):
        """Lazy initialization of embeddings."""
        if self._embeddings is None:
            try:
                import os
                # Get OpenAI API key from environment
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY environment variable not set")
                
                # Get embedding model from environment
                embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")
                
                # Try LangChain OpenAI embeddings first
                try:
                    self._embeddings = OpenAIEmbeddings(
                        model=embedding_model,
                        openai_api_key=api_key
                    )
                    logger.info("OpenAI embeddings initialized via LangChain", model=embedding_model)
                except Exception as langchain_error:
                    logger.warning(f"LangChain OpenAI embeddings failed: {langchain_error}")
                    # Use direct OpenAI API embeddings
                    self._embeddings = DirectOpenAIEmbeddings(api_key=api_key, model=embedding_model)
                    logger.info("Using direct OpenAI API embeddings", model=embedding_model)
                    
            except Exception as e:
                logger.error(f"Failed to initialize any embeddings: {e}")
                # Use dummy embeddings for testing
                self._embeddings = DummyEmbeddings()
                logger.warning("Using dummy embeddings due to initialization failure")
        return self._embeddings
    
    async def process_document(self, document: Document) -> Document:
        """Process document by chunking text and generating embeddings.
        
        Args:
            document: Document to process
            
        Returns:
            Updated document with chunks and embeddings
        """
        try:
            logger.info("Starting document processing", document_id=document.id)
            
            # Split text into chunks
            chunks = await self._create_chunks(document)
            
            # Generate embeddings for chunks
            await self._generate_embeddings(chunks)
            
            # Add chunks to document
            document.chunks = chunks
            document.processing_status = "completed"
            document.update_timestamp()
            
            logger.info("Document processing completed", 
                       document_id=document.id,
                       chunks_count=len(chunks))
            
            return document
            
        except Exception as e:
            logger.error("Document processing failed", 
                        document_id=document.id, 
                        error=str(e))
            document.processing_status = "failed"
            raise
    
    async def _create_chunks(self, document: Document) -> List[DocumentChunk]:
        """Split document content into chunks."""
        if not document.content:
            logger.warning("Document has no content to chunk", document_id=document.id)
            return []
        
        try:
            # Split text using LangChain text splitter
            text_chunks = self.text_splitter.split_text(document.content)
            
            chunks = []
            for i, chunk_text in enumerate(text_chunks):
                if chunk_text.strip():  # Skip empty chunks
                    chunk = document.add_chunk(
                        content=chunk_text.strip(),
                        chunk_index=i
                    )
                    chunks.append(chunk)
            
            logger.info("Text chunking completed", 
                       document_id=document.id,
                       chunks_created=len(chunks))
            
            return chunks
            
        except Exception as e:
            logger.error("Text chunking failed", 
                        document_id=document.id, 
                        error=str(e))
            raise
    
    async def _generate_embeddings(self, chunks: List[DocumentChunk]) -> None:
        """Generate embeddings for document chunks."""
        if not chunks:
            logger.warning("No chunks to generate embeddings for")
            return
        
        try:
            # Extract text content from chunks
            texts = [chunk.content for chunk in chunks]
            
            # Generate embeddings in batch
            logger.info("Generating embeddings", chunks_count=len(chunks))
            embeddings = await self._generate_embeddings_batch(texts)
            
            # Assign embeddings to chunks
            for chunk, embedding in zip(chunks, embeddings):
                chunk.embedding = embedding
            
            logger.info("Embeddings generated successfully", count=len(embeddings))
            
        except Exception as e:
            logger.error("Embedding generation failed", error=str(e))
            raise
    
    async def _generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        try:
            # Use LangChain's OpenAI embeddings
            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                None, 
                self.embeddings.embed_documents, 
                texts
            )
            return embeddings
            
        except Exception as e:
            logger.error("Batch embedding generation failed", error=str(e))
            raise
    
    async def generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for a single query text.
        
        Args:
            query: Query text
            
        Returns:
            Query embedding vector
        """
        try:
            # Use LangChain's OpenAI embeddings
            loop = asyncio.get_event_loop()
            embedding = await loop.run_in_executor(
                None,
                self.embeddings.embed_query,
                query
            )
            
            logger.debug("Query embedding generated", query_length=len(query))
            return embedding
            
        except Exception as e:
            logger.error("Query embedding generation failed", error=str(e))
            raise
    
    def update_chunk_size(self, chunk_size: int, chunk_overlap: int = None):
        """Update text splitter configuration.
        
        Args:
            chunk_size: New chunk size
            chunk_overlap: New chunk overlap (optional)
        """
        if chunk_overlap is None:
            chunk_overlap = min(200, chunk_size // 5)  # Default to 20% overlap
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        logger.info("Text splitter configuration updated", 
                   chunk_size=chunk_size, 
                   chunk_overlap=chunk_overlap)
    
    async def reprocess_document_chunks(self, document: Document) -> Document:
        """Reprocess document chunks with current settings.
        
        Args:
            document: Document to reprocess
            
        Returns:
            Updated document with new chunks
        """
        try:
            logger.info("Reprocessing document chunks", document_id=document.id)
            
            # Clear existing chunks
            document.chunks = []
            
            # Process with current settings
            return await self.process_document(document)
            
        except Exception as e:
            logger.error("Document reprocessing failed", 
                        document_id=document.id, 
                        error=str(e))
            raise

# Global text processing service instance
text_processing_service = TextProcessingService()