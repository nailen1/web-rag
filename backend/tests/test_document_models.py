import pytest
from datetime import datetime
from pydantic import ValidationError
from models.document import (
    Document, DocumentChunk, ChunkMetadata, QueryLog, DocumentSource,
    QueryRequest, QueryResponse, ProcessingStatus, FileType
)

class TestDocumentModels:
    """Unit tests for document data models."""
    
    def test_document_creation_valid(self):
        """Test creating a valid document."""
        doc = Document(
            title="Test Document",
            content="This is test content",
            file_path="/path/to/test.pdf",
            file_type=FileType.PDF,
            file_size=1024
        )
        
        assert doc.title == "Test Document"
        assert doc.content == "This is test content"
        assert doc.file_type == FileType.PDF
        assert doc.processing_status == ProcessingStatus.PENDING
        assert isinstance(doc.created_at, datetime)
        assert len(doc.chunks) == 0
    
    def test_document_file_size_validation(self):
        """Test file size validation."""
        with pytest.raises(ValidationError) as exc_info:
            Document(
                title="Large File",
                content="Content",
                file_path="/path/to/large.pdf",
                file_type=FileType.PDF,
                file_size=11 * 1024 * 1024  # 11MB - exceeds limit
            )
        
        assert "File size cannot exceed" in str(exc_info.value)
    
    def test_document_add_chunk(self):
        """Test adding chunks to document."""
        doc = Document(
            title="Test Document",
            content="This is test content",
            file_path="/path/to/test.pdf",
            file_type=FileType.PDF,
            file_size=1024
        )
        
        chunk = doc.add_chunk(
            content="First chunk content",
            chunk_index=0,
            page_number=1
        )
        
        assert len(doc.chunks) == 1
        assert chunk.content == "First chunk content"
        assert chunk.metadata.chunk_index == 0
        assert chunk.metadata.document_id == doc.id
        assert chunk.metadata.page_number == 1
    
    def test_chunk_metadata_creation(self):
        """Test chunk metadata creation."""
        metadata = ChunkMetadata(
            document_id="test-doc-id",
            document_title="Test Document",
            chunk_index=0,
            source_type=FileType.PDF,
            file_path="/path/to/test.pdf"
        )
        
        assert metadata.document_id == "test-doc-id"
        assert metadata.chunk_index == 0
        assert metadata.source_type == FileType.PDF
        assert isinstance(metadata.created_at, datetime)
    
    def test_document_chunk_embedding_validation(self):
        """Test embedding dimension validation."""
        metadata = ChunkMetadata(
            document_id="test-doc-id",
            document_title="Test Document",
            chunk_index=0,
            source_type=FileType.PDF,
            file_path="/path/to/test.pdf"
        )
        
        # Valid embedding (1536 dimensions)
        valid_embedding = [0.1] * 1536
        chunk = DocumentChunk(
            content="Test content",
            embedding=valid_embedding,
            metadata=metadata
        )
        assert len(chunk.embedding) == 1536
        
        # Invalid embedding (wrong dimensions)
        with pytest.raises(ValidationError) as exc_info:
            DocumentChunk(
                content="Test content",
                embedding=[0.1] * 512,  # Wrong dimension
                metadata=metadata
            )
        
        assert "Embedding must have 1536 dimensions" in str(exc_info.value)
    
    def test_query_request_validation(self):
        """Test query request validation."""
        # Valid request
        request = QueryRequest(
            query="What is machine learning?",
            max_results=5,
            temperature=0.7
        )
        
        assert request.query == "What is machine learning?"
        assert request.max_results == 5
        assert request.temperature == 0.7
        assert request.stream is True
        
        # Invalid max_results
        with pytest.raises(ValidationError):
            QueryRequest(
                query="Test query",
                max_results=25  # Exceeds limit
            )
        
        # Invalid temperature
        with pytest.raises(ValidationError):
            QueryRequest(
                query="Test query",
                temperature=3.0  # Exceeds limit
            )
    
    def test_query_log_creation(self):
        """Test query log creation."""
        log = QueryLog(
            query="What is AI?",
            response="AI is artificial intelligence...",
            sources_used=["doc1", "doc2"],
            processing_time=1.5,
            user_id="user123"
        )
        
        assert log.query == "What is AI?"
        assert log.processing_time == 1.5
        assert len(log.sources_used) == 2
        assert log.user_id == "user123"
        assert isinstance(log.created_at, datetime)
    
    def test_document_source_score_validation(self):
        """Test document source score validation."""
        # Valid score
        source = DocumentSource(
            title="Test Document",
            excerpt="This is an excerpt...",
            score=0.85
        )
        assert source.score == 0.85
        
        # Invalid score (too high)
        with pytest.raises(ValidationError):
            DocumentSource(
                title="Test Document",
                excerpt="This is an excerpt...",
                score=1.5  # Exceeds maximum
            )
        
        # Invalid score (negative)
        with pytest.raises(ValidationError):
            DocumentSource(
                title="Test Document",
                excerpt="This is an excerpt...",
                score=-0.1  # Below minimum
            )
    
    def test_document_get_chunks_with_embeddings(self):
        """Test filtering chunks with embeddings."""
        doc = Document(
            title="Test Document",
            content="This is test content",
            file_path="/path/to/test.pdf",
            file_type=FileType.PDF,
            file_size=1024
        )
        
        # Add chunk without embedding
        chunk1 = doc.add_chunk("Chunk 1", 0)
        
        # Add chunk with embedding
        chunk2 = doc.add_chunk("Chunk 2", 1)
        chunk2.embedding = [0.1] * 1536
        
        chunks_with_embeddings = doc.get_chunks_with_embeddings()
        assert len(chunks_with_embeddings) == 1
        assert chunks_with_embeddings[0].content == "Chunk 2"
    
    def test_document_update_timestamp(self):
        """Test timestamp update functionality."""
        doc = Document(
            title="Test Document",
            content="This is test content",
            file_path="/path/to/test.pdf",
            file_type=FileType.PDF,
            file_size=1024
        )
        
        original_time = doc.updated_at
        
        # Small delay to ensure timestamp difference
        import time
        time.sleep(0.01)
        
        doc.update_timestamp()
        assert doc.updated_at > original_time

# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])