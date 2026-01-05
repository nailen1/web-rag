from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum
import uuid

class ProcessingStatus(str, Enum):
    """Document processing status enumeration."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

class FileType(str, Enum):
    """Supported file types."""
    PDF = "pdf"
    TXT = "txt"
    DOCX = "docx"
    MD = "md"

class ChunkMetadata(BaseModel):
    """Metadata for document chunks."""
    document_id: str = Field(..., description="Parent document ID")
    document_title: str = Field(..., description="Original document title")
    chunk_index: int = Field(..., ge=0, description="Index of chunk within document")
    source_type: FileType = Field(..., description="Original file type")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    file_path: str = Field(..., description="Original file path")
    page_number: Optional[int] = Field(None, description="Page number for PDF files")
    section_title: Optional[str] = Field(None, description="Section or chapter title")
    
    class Config:
        use_enum_values = True
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class DocumentChunk(BaseModel):
    """Individual document chunk with embedding."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str = Field(..., min_length=1, max_length=10000, description="Chunk text content")
    embedding: Optional[List[float]] = Field(None, description="Vector embedding")
    metadata: ChunkMetadata = Field(..., description="Chunk metadata")
    
    @validator('embedding')
    def validate_embedding_dimension(cls, v):
        if v is not None and len(v) != 1536:
            raise ValueError('Embedding must have 1536 dimensions for OpenAI text-embedding-3-small')
        return v
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class Document(BaseModel):
    """Main document model."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = Field(..., min_length=1, max_length=500, description="Document title")
    content: str = Field(..., min_length=1, description="Full document content")
    file_path: str = Field(..., description="File system path")
    file_type: FileType = Field(..., description="Document file type")
    file_size: int = Field(..., ge=0, description="File size in bytes")
    processing_status: ProcessingStatus = Field(default=ProcessingStatus.PENDING)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    chunks: List[DocumentChunk] = Field(default_factory=list, description="Document chunks")
    
    @validator('file_size')
    def validate_file_size(cls, v):
        max_size = 10 * 1024 * 1024  # 10MB
        if v > max_size:
            raise ValueError(f'File size cannot exceed {max_size} bytes')
        return v
    
    def update_timestamp(self):
        """Update the updated_at timestamp."""
        self.updated_at = datetime.utcnow()
    
    def add_chunk(self, content: str, chunk_index: int, **metadata_kwargs) -> DocumentChunk:
        """Add a new chunk to the document."""
        chunk_metadata = ChunkMetadata(
            document_id=self.id,
            document_title=self.title,
            chunk_index=chunk_index,
            source_type=self.file_type,
            file_path=self.file_path,
            **metadata_kwargs
        )
        
        chunk = DocumentChunk(
            content=content,
            metadata=chunk_metadata
        )
        
        self.chunks.append(chunk)
        self.update_timestamp()
        return chunk
    
    def get_chunk_count(self) -> int:
        """Get the number of chunks in the document."""
        return len(self.chunks)
    
    def get_chunks_with_embeddings(self) -> List[DocumentChunk]:
        """Get only chunks that have embeddings."""
        return [chunk for chunk in self.chunks if chunk.embedding is not None]
    
    class Config:
        use_enum_values = True
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class QueryLog(BaseModel):
    """Query logging model."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str = Field(..., min_length=1, max_length=2000, description="User query")
    response: str = Field(..., description="Generated response")
    sources_used: List[str] = Field(default_factory=list, description="Source document IDs")
    processing_time: float = Field(..., ge=0, description="Processing time in seconds")
    user_id: Optional[str] = Field(None, description="User identifier")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class DocumentSource(BaseModel):
    """Source information for RAG responses."""
    title: str = Field(..., description="Document title")
    excerpt: str = Field(..., max_length=500, description="Relevant text excerpt")
    score: float = Field(..., ge=0, le=1, description="Similarity score")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
class QueryRequest(BaseModel):
    """Query request model."""
    query: str = Field(..., min_length=1, max_length=2000, description="User query")
    max_results: int = Field(default=5, ge=1, le=20, description="Maximum number of results")
    temperature: float = Field(default=0.7, ge=0, le=2, description="Response temperature")
    stream: bool = Field(default=True, description="Enable streaming response")
    metadata_filter: Optional[Dict[str, Any]] = Field(None, description="Metadata filter")

class QueryResponse(BaseModel):
    """Query response model."""
    response: str = Field(..., description="Generated response")
    sources: List[DocumentSource] = Field(default_factory=list, description="Source documents")
    query_id: str = Field(..., description="Query identifier")
    processing_time: float = Field(..., ge=0, description="Processing time in seconds")

class DocumentUploadRequest(BaseModel):
    """Document upload request model."""
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

class DocumentProcessingResponse(BaseModel):
    """Document processing response model."""
    document_id: str = Field(..., description="Document identifier")
    status: ProcessingStatus = Field(..., description="Processing status")
    chunks_created: int = Field(..., ge=0, description="Number of chunks created")
    embeddings_generated: int = Field(..., ge=0, description="Number of embeddings generated")
    message: Optional[str] = Field(None, description="Status message")
    
    class Config:
        use_enum_values = True