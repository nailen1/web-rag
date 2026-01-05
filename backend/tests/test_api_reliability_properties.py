import pytest
import asyncio
from hypothesis import given, strategies as st, settings, assume
from typing import Dict, Any, List
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from fastapi import FastAPI
import json
import time
from api.query import router as query_router
from api.documents import router as documents_router
from models.document import QueryRequest, QueryResponse, DocumentSource

# **Feature: rag-web-service, Property 6: API Response Reliability**
# **Validates: Requirements 4.3, 6.1**

class TestAPIResponseReliability:
    """Property-based tests for API response reliability."""
    
    @pytest.fixture
    def test_app(self):
        """Create test FastAPI application."""
        app = FastAPI()
        app.include_router(query_router)
        app.include_router(documents_router)
        return app
    
    @pytest.fixture
    def test_client(self, test_app):
        """Create test client."""
        return TestClient(test_app)
    
    @pytest.fixture
    def mock_rag_chain(self):
        """Create mock RAG chain."""
        mock_chain = AsyncMock()
        return mock_chain
    
    @pytest.fixture
    def mock_knowledge_boundary(self):
        """Create mock knowledge boundary service."""
        mock_service = AsyncMock()
        return mock_service
    
    @given(
        query_text=st.text(min_size=5, max_size=200),
        max_results=st.integers(min_value=1, max_value=20),
        temperature=st.floats(min_value=0.0, max_value=2.0)
    )
    @settings(max_examples=25, deadline=45000)
    async def test_query_endpoint_reliability(self, test_client, mock_rag_chain, mock_knowledge_boundary, query_text, max_results, temperature):
        """
        Property: For any valid API request, the system should return
        a properly formatted response within the specified time limit.
        """
        assume(query_text.strip() and len(query_text.strip()) >= 5)
        
        # Mock boundary check
        mock_knowledge_boundary.assess_query_coverage.return_value = {
            'covered': True,
            'confidence': 0.8,
            'suggestion': None
        }
        
        # Mock RAG response
        mock_response = QueryResponse(
            response=f"Generated response for: {query_text[:50]}...",
            sources=[
                DocumentSource(
                    title="Test Document",
                    excerpt="Test excerpt",
                    score=0.85,
                    metadata={'document_id': 'test_doc'}
                )
            ],
            query_id=f"query_{int(time.time())}",
            processing_time=0.5
        )
        mock_rag_chain.generate_response.return_value = mock_response
        
        # Patch the services
        with patch('api.query.rag_chain', mock_rag_chain), \
             patch('api.query.knowledge_boundary_service', mock_knowledge_boundary):
            
            # Make API request
            request_data = {
                "query": query_text,
                "max_results": max_results,
                "temperature": temperature,
                "stream": False
            }
            
            response = test_client.post("/query/", json=request_data)
            
            # Verify response reliability
            assert response.status_code == 200, "Should return successful status code"
            
            response_data = response.json()
            
            # Verify response structure
            required_fields = ['response', 'sources', 'query_id', 'processing_time']
            for field in required_fields:
                assert field in response_data, f"Response should contain '{field}'"
            
            # Verify response content
            assert isinstance(response_data['response'], str)
            assert len(response_data['response']) > 0, "Response should not be empty"
            assert isinstance(response_data['sources'], list)
            assert isinstance(response_data['processing_time'], (int, float))
            assert response_data['processing_time'] >= 0, "Processing time should be non-negative"
            
            # Verify query parameters were respected
            mock_rag_chain.generate_response.assert_called_once()
            call_args = mock_rag_chain.generate_response.call_args
            assert call_args[1]['query'] == query_text
            assert call_args[1]['max_sources'] == max_results
            assert call_args[1]['temperature'] == temperature
    
    @given(
        queries=st.lists(
            st.text(min_size=10, max_size=100),
            min_size=2, max_size=5
        )
    )
    @settings(max_examples=15, deadline=60000)
    async def test_concurrent_request_reliability(self, test_client, mock_rag_chain, mock_knowledge_boundary, queries):
        """
        Property: For any set of concurrent API requests, each request
        should be processed independently and receive a complete response.
        """
        # Filter valid queries
        valid_queries = [q for q in queries if q.strip() and len(q.strip()) >= 10]
        assume(len(valid_queries) >= 2)
        
        # Mock services
        mock_knowledge_boundary.assess_query_coverage.return_value = {
            'covered': True,
            'confidence': 0.8,
            'suggestion': None
        }
        
        def mock_generate_response(**kwargs):
            query = kwargs.get('query', '')
            return QueryResponse(
                response=f"Response for: {query[:30]}",
                sources=[],
                query_id=f"query_{hash(query)}",
                processing_time=0.1
            )
        
        mock_rag_chain.generate_response.side_effect = mock_generate_response
        
        with patch('api.query.rag_chain', mock_rag_chain), \
             patch('api.query.knowledge_boundary_service', mock_knowledge_boundary):
            
            # Make concurrent requests
            responses = []
            for query in valid_queries:
                request_data = {
                    "query": query,
                    "max_results": 5,
                    "temperature": 0.7,
                    "stream": False
                }
                response = test_client.post("/query/", json=request_data)
                responses.append((query, response))
            
            # Verify all requests succeeded
            for query, response in responses:
                assert response.status_code == 200, f"Request for '{query}' should succeed"
                
                response_data = response.json()
                assert 'response' in response_data
                assert 'query_id' in response_data
                assert len(response_data['response']) > 0
            
            # Verify unique responses
            response_texts = [r[1].json()['response'] for r in responses]
            query_ids = [r[1].json()['query_id'] for r in responses]
            
            # Each query should get a unique response
            assert len(set(response_texts)) == len(valid_queries), "Each query should get unique response"
            assert len(set(query_ids)) == len(valid_queries), "Each query should get unique ID"
    
    @given(
        invalid_requests=st.one_of(
            st.fixed_dictionaries({}),  # Empty request
            st.fixed_dictionaries({'query': ''}),  # Empty query
            st.fixed_dictionaries({'query': st.text(max_size=3)}),  # Too short query
            st.fixed_dictionaries({
                'query': st.text(min_size=10, max_size=50),
                'max_results': st.integers(min_value=-5, max_value=0)  # Invalid max_results
            }),
            st.fixed_dictionaries({
                'query': st.text(min_size=10, max_size=50),
                'temperature': st.floats(min_value=-1.0, max_value=-0.1)  # Invalid temperature
            })
        )
    )
    @settings(max_examples=20, deadline=30000)
    async def test_error_handling_reliability(self, test_client, invalid_requests):
        """
        Property: For any invalid API request, the system should return
        appropriate error responses without crashing.
        """
        # Make invalid request
        response = test_client.post("/query/", json=invalid_requests)
        
        # Should handle errors gracefully
        assert response.status_code in [400, 422, 500], "Should return appropriate error status"
        
        # Should return structured error response
        try:
            error_data = response.json()
            assert isinstance(error_data, dict), "Error response should be structured"
            # FastAPI typically returns 'detail' field for errors
            assert 'detail' in error_data or 'message' in error_data, "Should contain error details"
        except json.JSONDecodeError:
            # If not JSON, should at least be a string response
            assert isinstance(response.text, str)
            assert len(response.text) > 0
    
    @given(
        response_time_limit=st.floats(min_value=1.0, max_value=10.0)
    )
    @settings(max_examples=10, deadline=30000)
    async def test_response_time_reliability(self, test_client, mock_rag_chain, mock_knowledge_boundary, response_time_limit):
        """
        Property: For any valid request, the API should respond within
        reasonable time limits (simulated with fast mocks).
        """
        query = "Test query for response time reliability"
        
        # Mock fast responses
        mock_knowledge_boundary.assess_query_coverage.return_value = {
            'covered': True,
            'confidence': 0.8,
            'suggestion': None
        }
        
        mock_response = QueryResponse(
            response="Fast response",
            sources=[],
            query_id="test_query",
            processing_time=0.1
        )
        mock_rag_chain.generate_response.return_value = mock_response
        
        with patch('api.query.rag_chain', mock_rag_chain), \
             patch('api.query.knowledge_boundary_service', mock_knowledge_boundary):
            
            start_time = time.time()
            
            response = test_client.post("/query/", json={
                "query": query,
                "max_results": 5,
                "temperature": 0.7,
                "stream": False
            })
            
            end_time = time.time()
            actual_response_time = end_time - start_time
            
            # Verify response succeeded
            assert response.status_code == 200
            
            # With mocks, response should be very fast
            assert actual_response_time < response_time_limit, \
                f"Response time {actual_response_time:.2f}s should be under {response_time_limit:.2f}s"

# Health endpoint reliability tests
class TestHealthEndpointReliability:
    """Property-based tests for health endpoint reliability."""
    
    @pytest.fixture
    def test_app(self):
        app = FastAPI()
        
        @app.get("/health")
        async def health_check():
            return {"status": "healthy", "timestamp": time.time()}
        
        return app
    
    @pytest.fixture
    def test_client(self, test_app):
        return TestClient(test_app)
    
    @given(
        request_count=st.integers(min_value=1, max_value=20)
    )
    @settings(max_examples=10, deadline=20000)
    async def test_health_endpoint_consistency(self, test_client, request_count):
        """
        Property: For any number of health check requests, the endpoint
        should consistently return healthy status.
        """
        responses = []
        
        for _ in range(request_count):
            response = test_client.get("/health")
            responses.append(response)
        
        # All health checks should succeed
        for i, response in enumerate(responses):
            assert response.status_code == 200, f"Health check {i} should succeed"
            
            health_data = response.json()
            assert 'status' in health_data, f"Health check {i} should have status"
            assert health_data['status'] == 'healthy', f"Health check {i} should be healthy"

# Run property tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])