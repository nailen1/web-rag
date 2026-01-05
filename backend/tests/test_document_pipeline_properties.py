import pytest
import asyncio
import tempfile
import os
from hypothesis import given, strategies as st, settings
from typing import List
from models.document import Document, FileType, ProcessingStatus
from services.text_processing import TextProcessingService
from services.document_parser import DocumentParser

# **Feature: rag-web-service, Property 1: Document Processing Pipeline Integrity**
# **Validates: Requirements 1.1, 1.2, 1.5**

class TestDocumentProcessingPipeline:
    """Property-based tests for document processing pipeline integrity."""
    
    @pytest.fixture
    def text_processor(self):
        """Create a test text processing service."""
        return TextProcessingService()
    
    @pytest.fixture
    def document_parser(self):
        """Create a test document parser."""
        return DocumentParser()
    
    @given(
        content=st.text(min_size=100, max_size=5000),
        title=st.text(min_size=5, max_size=100)
    )
    @settings(max_examples=50, deadline=60000)
    async def test_document_processing_pipeline_integrity(self, text_processor, content, title):
        """
        Property: For any valid text document, the processing pipeline should:
        1. Successfully chunk the document
        2. Generate embeddings for all chunks
        3. Store chunks with proper metadata
        4. Update processing status appropriately
        
        This validates the complete document processing workflow.
        """
        # Create a test document
        document = Document(
            title=title,
            content=content,
            file_path="/test/path.txt",
            file_type=FileType.TXT,
            file_size=len(content.encode('utf-8')),
            processing_status=ProcessingStatus.PENDING
        )
        
        # Process the document
        processed_doc = await text_processor.process_document(document)
        
        # Verify pipeline integrity
        assert processed_doc.processing_status == ProcessingStatus.COMPLETED
        assert len(processed_doc.chunks) > 0, "Document should be chunked"
        
        # Verify all chunks have embeddings
        chunks_with_embeddings = processed_doc.get_chunks_with_embeddings()
        assert len(chunks_with_embeddings) == len(processed_doc.chunks), \
            "All chunks should have embeddings"
        
        # Verify chunk metadata integrity
        for i, chunk in enumerate(processed_doc.chunks):
            assert chunk.metadata.document_id == document.id
            assert chunk.metadata.document_title == document.title
            assert chunk.metadata.chunk_index == i
            assert chunk.metadata.source_type == document.file_type
            assert len(chunk.content.strip()) > 0, "Chunk should have content"
            assert len(chunk.embedding) == 1536, "Embedding should have correct dimensions"
    
    @given(
        documents_data=st.lists(
            st.fixed_dictionaries({
                'title': st.text(min_size=5, max_size=50),
                'content': st.text(min_size=50, max_size=2000)
            }),
            min_size=1, max_size=5
        )
    )
    @settings(max_examples=20, deadline=120000)
    async def test_batch_processing_consistency(self, text_processor, documents_data):
        """
        Property: For any batch of documents processed through the pipeline,
        each document should be processed independently and completely.
        """
        documents = []
        for data in documents_data:
            doc = Document(
                title=data['title'],
                content=data['content'],
                file_path=f"/test/{data['title']}.txt",
                file_type=FileType.TXT,
                file_size=len(data['content'].encode('utf-8'))
            )
            documents.append(doc)
        
        # Process all documents
        processed_docs = []
        for doc in documents:
            processed_doc = await text_processor.process_document(doc)
            processed_docs.append(processed_doc)
        
        # Verify each document was processed completely
        for original, processed in zip(documents, processed_docs):
            assert processed.id == original.id
            assert processed.processing_status == ProcessingStatus.COMPLETED
            assert len(processed.chunks) > 0
            
            # Verify chunk uniqueness within document
            chunk_contents = [chunk.content for chunk in processed.chunks]
            assert len(chunk_contents) == len(set(chunk_contents)) or \
                   any(len(content) < 50 for content in chunk_contents), \
                   "Chunks should be unique unless very short"
    
    @given(
        chunk_size=st.integers(min_value=100, max_value=2000),
        chunk_overlap=st.integers(min_value=0, max_value=500)
    )
    @settings(max_examples=10, deadline=30000)
    async def test_chunking_configuration_consistency(self, text_processor, chunk_size, chunk_overlap):
        """
        Property: For any valid chunking configuration, the text splitter
        should produce consistent and non-empty chunks.
        """
        # Ensure overlap is not larger than chunk size
        chunk_overlap = min(chunk_overlap, chunk_size // 2)
        
        # Update text processor configuration
        text_processor.update_chunk_size(chunk_size, chunk_overlap)
        
        # Create test document with sufficient content
        content = "This is a test document. " * (chunk_size // 10)  # Ensure enough content
        document = Document(
            title="Test Document",
            content=content,
            file_path="/test/test.txt",
            file_type=FileType.TXT,
            file_size=len(content.encode('utf-8'))
        )
        
        # Process document
        processed_doc = await text_processor.process_document(document)
        
        # Verify chunking consistency
        assert len(processed_doc.chunks) > 0, "Should produce at least one chunk"
        
        for chunk in processed_doc.chunks:
            assert len(chunk.content) <= chunk_size + 100, \
                "Chunk size should not significantly exceed configured size"
            assert len(chunk.content.strip()) > 0, "Chunks should not be empty"
            assert chunk.embedding is not None, "All chunks should have embeddings"

# File format support property test
class TestFileFormatSupport:
    """Property-based tests for file format support universality."""
    
    @pytest.fixture
    def parser(self):
        return DocumentParser()
    
    @given(
        content=st.text(min_size=10, max_size=1000),
        file_extension=st.sampled_from(['.txt', '.md'])
    )
    @settings(max_examples=20, deadline=30000)
    async def test_supported_format_processing(self, parser, content, file_extension):
        """
        Property: For any supported file format and valid content,
        the parser should successfully extract text without errors.
        """
        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix=file_extension, delete=False) as f:
            f.write(content)
            temp_path = f.name
        
        try:
            # Parse the file
            result = await parser.parse_file(temp_path)
            
            # Verify parsing success
            assert 'content' in result
            assert 'title' in result
            assert 'file_type' in result
            assert len(result['content']) > 0, "Parsed content should not be empty"
            assert result['file_type'] in [FileType.TXT, FileType.MD]
            
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)

# Run property tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])