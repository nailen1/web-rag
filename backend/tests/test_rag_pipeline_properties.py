import pytest
import asyncio
from hypothesis import given, strategies as st, settings, assume
from typing import List
from unittest.mock import AsyncMock, MagicMock
from models.document import DocumentSource, QueryResponse
from services.rag_chain import RAGChain
from services.vector_search import VectorSearchService

# **Feature: rag-web-service, Property 4: RAG Pipeline Completeness**
# **Validates: Requirements 2.1, 2.2, 2.3, 2.4**

class TestRAGPipelineCompleteness:
    """Property-based tests for RAG pipeline completeness."""
    
    @pytest.fixture
    def mock_vector_search(self):
        """Create mock vector search service."""
        mock_service = AsyncMock(spec=VectorSearchService)
        return mock_service
    
    @pytest.fixture
    def mock_llm(self):
        """Create mock LLM."""
        mock_llm = AsyncMock()
        mock_llm.temperature = 0.7
        mock_llm.model_name = "gpt-4-turbo-preview"
        return mock_llm
    
    @pytest.fixture
    def rag_chain_with_mocks(self, mock_vector_search, mock_llm):
        """Create RAG chain with mocked dependencies."""
        chain = RAGChain()
        chain.vector_search = mock_vector_search
        chain.llm = mock_llm
        return chain
    
    @given(
        query=st.text(min_size=5, max_size=200),
        num_sources=st.integers(min_value=1, max_value=10)
    )
    @settings(max_examples=30, deadline=30000)
    async def test_rag_pipeline_completeness(self, rag_chain_with_mocks, query, num_sources):
        """
        Property: For any user query, the RAG pipeline should:
        1. Vectorize the query
        2. Retrieve relevant chunks
        3. Generate a response using those chunks as context
        4. Include source information in the response
        
        This validates the complete RAG workflow.
        """
        # Assume query is meaningful (not just whitespace)
        assume(query.strip() and len(query.strip()) >= 5)
        
        # Mock document sources
        mock_sources = []
        for i in range(num_sources):
            source = DocumentSource(
                title=f"Document {i+1}",
                excerpt=f"This is content from document {i+1} related to the query.",
                score=0.8 - (i * 0.1),  # Decreasing scores
                metadata={'document_id': f'doc_{i+1}', 'chunk_index': i}
            )
            mock_sources.append(source)
        
        # Configure mocks
        rag_chain_with_mocks.vector_search.search_with_reranking.return_value = mock_sources
        
        # Mock LLM response
        mock_response = MagicMock()
        mock_response.content = f"Based on the provided documents, here is the answer to: {query[:50]}..."
        rag_chain_with_mocks.llm.ainvoke.return_value = mock_response
        
        # Execute RAG pipeline
        response = await rag_chain_with_mocks.generate_response(
            query=query,
            max_sources=num_sources,
            stream=False
        )
        
        # Verify pipeline completeness
        assert isinstance(response, QueryResponse), "Should return QueryResponse object"
        assert response.response is not None, "Should generate a response"
        assert len(response.response) > 0, "Response should not be empty"
        assert len(response.sources) == num_sources, "Should include all retrieved sources"
        assert response.processing_time >= 0, "Processing time should be non-negative"
        assert response.query_id is not None, "Should have a query ID"
        
        # Verify vector search was called
        rag_chain_with_mocks.vector_search.search_with_reranking.assert_called_once()
        
        # Verify LLM was called with proper context
        rag_chain_with_mocks.llm.ainvoke.assert_called_once()
        
        # Verify sources are properly formatted
        for source in response.sources:
            assert isinstance(source, DocumentSource)
            assert source.title is not None
            assert source.excerpt is not None
            assert 0 <= source.score <= 1
            assert isinstance(source.metadata, dict)
    
    @given(
        queries=st.lists(
            st.text(min_size=10, max_size=100),
            min_size=1, max_size=5
        )
    )
    @settings(max_examples=15, deadline=45000)
    async def test_batch_query_consistency(self, rag_chain_with_mocks, queries):
        """
        Property: For any batch of queries processed through the RAG pipeline,
        each query should be processed independently and completely.
        """
        # Filter out empty or whitespace-only queries
        valid_queries = [q for q in queries if q.strip() and len(q.strip()) >= 10]
        assume(len(valid_queries) > 0)
        
        # Mock consistent responses
        mock_sources = [
            DocumentSource(
                title="Test Document",
                excerpt="Test content for the query.",
                score=0.85,
                metadata={'document_id': 'test_doc', 'chunk_index': 0}
            )
        ]
        
        rag_chain_with_mocks.vector_search.search_with_reranking.return_value = mock_sources
        
        mock_response = MagicMock()
        mock_response.content = "Generated response based on context."
        rag_chain_with_mocks.llm.ainvoke.return_value = mock_response
        
        # Process all queries
        responses = []
        for query in valid_queries:
            response = await rag_chain_with_mocks.generate_response(
                query=query,
                stream=False
            )
            responses.append(response)
        
        # Verify each query was processed completely
        assert len(responses) == len(valid_queries)
        
        for i, response in enumerate(responses):
            assert isinstance(response, QueryResponse)
            assert response.response is not None
            assert len(response.sources) > 0
            assert response.processing_time >= 0
            
            # Each response should have unique query ID
            query_ids = [r.query_id for r in responses]
            assert len(set(query_ids)) == len(query_ids), "Query IDs should be unique"
    
    @given(
        query=st.text(min_size=10, max_size=100),
        temperature=st.floats(min_value=0.0, max_value=2.0)
    )
    @settings(max_examples=20, deadline=20000)
    async def test_temperature_parameter_handling(self, rag_chain_with_mocks, query, temperature):
        """
        Property: For any valid temperature parameter, the RAG chain should
        properly configure the LLM and generate responses.
        """
        assume(query.strip() and len(query.strip()) >= 10)
        
        # Mock sources and response
        mock_sources = [
            DocumentSource(
                title="Test Document",
                excerpt="Test content.",
                score=0.8,
                metadata={'document_id': 'test'}
            )
        ]
        
        rag_chain_with_mocks.vector_search.search_with_reranking.return_value = mock_sources
        
        mock_response = MagicMock()
        mock_response.content = "Response with specified temperature."
        rag_chain_with_mocks.llm.ainvoke.return_value = mock_response
        
        # Generate response with specified temperature
        response = await rag_chain_with_mocks.generate_response(
            query=query,
            temperature=temperature,
            stream=False
        )
        
        # Verify temperature was set
        assert rag_chain_with_mocks.llm.temperature == temperature
        
        # Verify response was generated
        assert isinstance(response, QueryResponse)
        assert response.response is not None
    
    @given(
        query=st.text(min_size=5, max_size=100)
    )
    @settings(max_examples=15, deadline=20000)
    async def test_no_sources_handling(self, rag_chain_with_mocks, query):
        """
        Property: For any query that returns no sources, the RAG pipeline
        should handle this gracefully and provide an appropriate response.
        """
        assume(query.strip() and len(query.strip()) >= 5)
        
        # Mock no sources found
        rag_chain_with_mocks.vector_search.search_with_reranking.return_value = []
        
        # Generate response
        response = await rag_chain_with_mocks.generate_response(
            query=query,
            stream=False
        )
        
        # Verify graceful handling
        assert isinstance(response, QueryResponse)
        assert response.response is not None
        assert len(response.response) > 0
        assert len(response.sources) == 0
        assert response.processing_time >= 0
        
        # Should indicate lack of information
        assert any(phrase in response.response.lower() for phrase in [
            "don't have enough information",
            "knowledge base",
            "cannot answer",
            "not available"
        ]), "Should indicate lack of information in knowledge base"

# Knowledge boundary recognition property test
class TestKnowledgeBoundaryRecognition:
    """Property-based tests for knowledge boundary recognition."""
    
    @pytest.fixture
    def mock_vector_search(self):
        mock_service = AsyncMock(spec=VectorSearchService)
        return mock_service
    
    @pytest.fixture
    def rag_chain_with_mock_search(self, mock_vector_search):
        chain = RAGChain()
        chain.vector_search = mock_vector_search
        return chain
    
    @given(
        query=st.text(min_size=10, max_size=100),
        max_score=st.floats(min_value=0.0, max_value=1.0)
    )
    @settings(max_examples=20, deadline=15000)
    async def test_knowledge_boundary_recognition(self, rag_chain_with_mock_search, query, max_score):
        """
        Property: For any query about topics not present in the knowledge base,
        the system should explicitly state that it cannot answer based on available knowledge.
        """
        assume(query.strip() and len(query.strip()) >= 10)
        
        # Mock sources with varying scores
        if max_score > 0.7:
            # High score - within boundary
            mock_sources = [
                DocumentSource(
                    title="Relevant Document",
                    excerpt="Highly relevant content.",
                    score=max_score,
                    metadata={'document_id': 'relevant'}
                )
            ]
        elif max_score > 0.5:
            # Medium score - partial boundary
            mock_sources = [
                DocumentSource(
                    title="Somewhat Relevant Document",
                    excerpt="Partially relevant content.",
                    score=max_score,
                    metadata={'document_id': 'partial'}
                )
            ]
        else:
            # Low score - outside boundary
            mock_sources = [
                DocumentSource(
                    title="Irrelevant Document",
                    excerpt="Not very relevant content.",
                    score=max_score,
                    metadata={'document_id': 'irrelevant'}
                )
            ]
        
        rag_chain_with_mock_search.vector_search.search_documents.return_value = mock_sources
        
        # Check knowledge boundary
        boundary_check = await rag_chain_with_mock_search.check_knowledge_boundary(query)
        
        # Verify boundary recognition
        assert isinstance(boundary_check, dict)
        assert 'within_boundary' in boundary_check
        assert 'confidence' in boundary_check
        assert isinstance(boundary_check['within_boundary'], bool)
        assert 0 <= boundary_check['confidence'] <= 1
        
        # Verify boundary logic
        if max_score > 0.7:
            assert boundary_check['within_boundary'] is True
        else:
            # For lower scores, should be outside boundary or provide suggestion
            if not boundary_check['within_boundary']:
                assert 'suggestion' in boundary_check
                assert boundary_check['suggestion'] is not None

# Run property tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])