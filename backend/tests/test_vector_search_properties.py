import pytest
import asyncio
from hypothesis import given, strategies as st, settings, assume
from typing import List, Dict, Any
from unittest.mock import AsyncMock, MagicMock
import numpy as np
from models.document import DocumentSource
from services.vector_search import VectorSearchService
from database.qdrant_client import QdrantVectorStore
from services.text_processing import TextProcessingService

# **Feature: rag-web-service, Property 9: Vector Search Similarity Ranking**
# **Validates: Requirements 5.2**

class TestVectorSearchSimilarityRanking:
    """Property-based tests for vector search similarity ranking."""
    
    @pytest.fixture
    def mock_vector_store(self):
        """Create mock vector store."""
        mock_store = AsyncMock(spec=QdrantVectorStore)
        return mock_store
    
    @pytest.fixture
    def mock_text_processor(self):
        """Create mock text processor."""
        mock_processor = AsyncMock(spec=TextProcessingService)
        return mock_processor
    
    @pytest.fixture
    def vector_search_with_mocks(self, mock_vector_store, mock_text_processor):
        """Create vector search service with mocked dependencies."""
        service = VectorSearchService()
        service.vector_store = mock_vector_store
        service.text_processor = mock_text_processor
        return service
    
    @given(
        query=st.text(min_size=5, max_size=100),
        num_results=st.integers(min_value=2, max_value=10)
    )
    @settings(max_examples=25, deadline=30000)
    async def test_similarity_ranking_order(self, vector_search_with_mocks, query, num_results):
        """
        Property: For any vector search query, results should be returned
        in descending order of similarity score, with more relevant documents first.
        """
        assume(query.strip() and len(query.strip()) >= 5)
        
        # Generate mock search results with decreasing scores
        mock_results = []
        base_score = 0.95
        for i in range(num_results):
            score = base_score - (i * 0.1)  # Decreasing scores
            if score < 0:
                score = 0.1  # Minimum score
            
            result = {
                'id': f'doc_{i}',
                'score': score,
                'content': f'Content for document {i} related to {query[:20]}',
                'metadata': {
                    'document_title': f'Document {i}',
                    'document_id': f'doc_{i}',
                    'chunk_index': i,
                    'source_type': 'txt',
                    'file_path': f'/path/doc_{i}.txt'
                }
            }
            mock_results.append(result)
        
        # Configure mocks
        vector_search_with_mocks.text_processor.generate_query_embedding.return_value = [0.1] * 1536
        vector_search_with_mocks.vector_store.search_similar.return_value = mock_results
        
        # Perform search
        sources = await vector_search_with_mocks.search_documents(
            query=query,
            max_results=num_results
        )
        
        # Verify similarity ranking order
        assert len(sources) == num_results, "Should return requested number of results"
        
        # Check that scores are in descending order
        scores = [source.score for source in sources]
        assert scores == sorted(scores, reverse=True), \
            "Results should be ordered by descending similarity score"
        
        # Verify all scores are valid
        for score in scores:
            assert 0 <= score <= 1, "Scores should be between 0 and 1"
        
        # Verify first result has highest score
        if len(sources) > 1:
            assert sources[0].score >= sources[-1].score, \
                "First result should have highest or equal score"
    
    @given(
        queries=st.lists(
            st.text(min_size=10, max_size=50),
            min_size=2, max_size=5
        )
    )
    @settings(max_examples=15, deadline=45000)
    async def test_ranking_consistency_across_queries(self, vector_search_with_mocks, queries):
        """
        Property: For any set of different queries, the ranking mechanism
        should consistently apply the same ordering logic.
        """
        # Filter valid queries
        valid_queries = [q for q in queries if q.strip() and len(q.strip()) >= 10]
        assume(len(valid_queries) >= 2)
        
        # Mock consistent embeddings and results
        vector_search_with_mocks.text_processor.generate_query_embedding.return_value = [0.1] * 1536
        
        all_rankings = []
        
        for query in valid_queries:
            # Generate mock results with random but consistent scores
            mock_results = []
            scores = [0.9, 0.8, 0.7, 0.6, 0.5]  # Predefined descending scores
            
            for i, score in enumerate(scores):
                result = {
                    'id': f'doc_{i}',
                    'score': score,
                    'content': f'Content {i} for query: {query[:20]}',
                    'metadata': {
                        'document_title': f'Document {i}',
                        'document_id': f'doc_{i}',
                        'chunk_index': i
                    }
                }
                mock_results.append(result)
            
            vector_search_with_mocks.vector_store.search_similar.return_value = mock_results
            
            # Perform search
            sources = await vector_search_with_mocks.search_documents(query=query)
            rankings = [source.score for source in sources]
            all_rankings.append(rankings)
        
        # Verify consistent ranking behavior
        for rankings in all_rankings:
            # Each ranking should be in descending order
            assert rankings == sorted(rankings, reverse=True), \
                "Each query should produce descending score order"
            
            # Should have same structure (same number of results)
            assert len(rankings) == len(all_rankings[0]), \
                "All queries should return same number of results"
    
    @given(
        score_threshold=st.floats(min_value=0.1, max_value=0.9),
        num_candidates=st.integers(min_value=5, max_value=15)
    )
    @settings(max_examples=20, deadline=25000)
    async def test_score_threshold_filtering(self, vector_search_with_mocks, score_threshold, num_candidates):
        """
        Property: For any score threshold, only results with scores above
        the threshold should be returned, maintaining ranking order.
        """
        query = "test query for threshold filtering"
        
        # Generate candidates with scores both above and below threshold
        mock_results = []
        for i in range(num_candidates):
            # Create scores that span across the threshold
            score = 0.1 + (i / num_candidates) * 0.8  # Scores from 0.1 to 0.9
            
            result = {
                'id': f'doc_{i}',
                'score': score,
                'content': f'Content {i}',
                'metadata': {
                    'document_title': f'Document {i}',
                    'document_id': f'doc_{i}',
                    'chunk_index': i
                }
            }
            mock_results.append(result)
        
        # Sort by score descending (as Qdrant would return)
        mock_results.sort(key=lambda x: x['score'], reverse=True)
        
        # Configure mocks
        vector_search_with_mocks.text_processor.generate_query_embedding.return_value = [0.1] * 1536
        vector_search_with_mocks.vector_store.search_similar.return_value = mock_results
        
        # Perform search with threshold
        sources = await vector_search_with_mocks.search_documents(
            query=query,
            score_threshold=score_threshold
        )
        
        # Verify threshold filtering
        for source in sources:
            assert source.score >= score_threshold, \
                f"All results should have score >= {score_threshold}"
        
        # Verify ranking is maintained
        if len(sources) > 1:
            scores = [source.score for source in sources]
            assert scores == sorted(scores, reverse=True), \
                "Filtered results should maintain descending order"
        
        # Verify we didn't get results below threshold
        expected_count = sum(1 for r in mock_results if r['score'] >= score_threshold)
        assert len(sources) == expected_count, \
            "Should return exactly the number of results above threshold"
    
    @given(
        metadata_filters=st.dictionaries(
            st.sampled_from(['document_type', 'category', 'author']),
            st.sampled_from(['pdf', 'txt', 'research', 'tutorial', 'john', 'jane']),
            min_size=1, max_size=2
        )
    )
    @settings(max_examples=15, deadline=20000)
    async def test_metadata_filtering_with_ranking(self, vector_search_with_mocks, metadata_filters):
        """
        Property: For any metadata filter, results should be filtered correctly
        while maintaining similarity score ranking.
        """
        query = "test query with metadata filtering"
        
        # Generate mock results with varying metadata
        mock_results = []
        scores = [0.9, 0.8, 0.7, 0.6, 0.5]
        
        for i, score in enumerate(scores):
            # Create metadata that may or may not match filter
            metadata = {
                'document_title': f'Document {i}',
                'document_id': f'doc_{i}',
                'chunk_index': i,
                'document_type': 'pdf' if i % 2 == 0 else 'txt',
                'category': 'research' if i < 3 else 'tutorial',
                'author': 'john' if i % 3 == 0 else 'jane'
            }
            
            result = {
                'id': f'doc_{i}',
                'score': score,
                'content': f'Content {i}',
                'metadata': metadata
            }
            mock_results.append(result)
        
        # Configure mocks
        vector_search_with_mocks.text_processor.generate_query_embedding.return_value = [0.1] * 1536
        vector_search_with_mocks.vector_store.search_similar.return_value = mock_results
        
        # Perform search with metadata filter
        sources = await vector_search_with_mocks.search_documents(
            query=query,
            metadata_filter=metadata_filters
        )
        
        # Verify metadata filtering was applied
        # (Note: In real implementation, filtering happens in vector store)
        # Here we verify the service calls the vector store with correct filter
        vector_search_with_mocks.vector_store.search_similar.assert_called_once()
        call_args = vector_search_with_mocks.vector_store.search_similar.call_args
        assert call_args[1]['metadata_filter'] == metadata_filters
        
        # Verify ranking is maintained in returned results
        if len(sources) > 1:
            scores = [source.score for source in sources]
            assert scores == sorted(scores, reverse=True), \
                "Filtered results should maintain score ranking"

# Metadata filtering accuracy property test
class TestMetadataFilteringAccuracy:
    """Property-based tests for metadata filtering accuracy."""
    
    @pytest.fixture
    def vector_search_service(self):
        return VectorSearchService()
    
    @given(
        filter_conditions=st.dictionaries(
            st.sampled_from(['type', 'category', 'status']),
            st.sampled_from(['pdf', 'txt', 'active', 'archived', 'research', 'tutorial']),
            min_size=1, max_size=3
        )
    )
    @settings(max_examples=10, deadline=15000)
    async def test_metadata_filter_construction(self, vector_search_service, filter_conditions):
        """
        Property: For any metadata filter conditions, the search service
        should properly construct and pass filter parameters to the vector store.
        """
        # Mock the vector store
        mock_vector_store = AsyncMock()
        mock_vector_store.search_similar.return_value = []
        vector_search_service.vector_store = mock_vector_store
        
        # Mock text processor
        mock_text_processor = AsyncMock()
        mock_text_processor.generate_query_embedding.return_value = [0.1] * 1536
        vector_search_service.text_processor = mock_text_processor
        
        # Perform search with metadata filter
        await vector_search_service.search_documents(
            query="test query",
            metadata_filter=filter_conditions
        )
        
        # Verify filter was passed correctly
        mock_vector_store.search_similar.assert_called_once()
        call_args = mock_vector_store.search_similar.call_args
        
        assert 'metadata_filter' in call_args[1]
        assert call_args[1]['metadata_filter'] == filter_conditions

# Run property tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])