import pytest
import asyncio
from hypothesis import given, strategies as st, settings, assume
from typing import List, Dict, Any
from unittest.mock import AsyncMock, MagicMock
from models.document import DocumentSource
from services.knowledge_boundary import KnowledgeBoundaryService
from services.vector_search import VectorSearchService

# **Feature: rag-web-service, Property 5: Knowledge Boundary Recognition**
# **Validates: Requirements 2.5**

class TestKnowledgeBoundaryRecognition:
    """Property-based tests for knowledge boundary recognition."""
    
    @pytest.fixture
    def mock_vector_search(self):
        """Create mock vector search service."""
        mock_service = AsyncMock(spec=VectorSearchService)
        return mock_service
    
    @pytest.fixture
    def boundary_service_with_mock(self, mock_vector_search):
        """Create knowledge boundary service with mocked dependencies."""
        service = KnowledgeBoundaryService()
        service.vector_search = mock_vector_search
        return service
    
    @given(
        query=st.text(min_size=10, max_size=200),
        max_score=st.floats(min_value=0.0, max_value=1.0)
    )
    @settings(max_examples=30, deadline=45000)
    async def test_boundary_recognition_consistency(self, boundary_service_with_mock, query, max_score):
        """
        Property: For any query about topics not present in the knowledge base,
        the system should explicitly state that it cannot answer based on available knowledge.
        
        The boundary recognition should be consistent based on similarity scores.
        """
        assume(query.strip() and len(query.strip()) >= 10)
        
        # Create mock sources based on max_score
        mock_sources = []
        if max_score > 0.1:  # Only create sources if score is meaningful
            num_sources = min(3, int(max_score * 5))  # More sources for higher scores
            for i in range(num_sources):
                source_score = max_score - (i * 0.1)
                if source_score > 0:
                    source = DocumentSource(
                        title=f"Document {i+1}",
                        excerpt=f"Content related to query with score {source_score:.2f}",
                        score=source_score,
                        metadata={'document_id': f'doc_{i+1}'}
                    )
                    mock_sources.append(source)
        
        # Configure mock to return sources for different thresholds
        def mock_search_side_effect(query, max_results, score_threshold, **kwargs):
            return [s for s in mock_sources if s.score >= score_threshold]
        
        boundary_service_with_mock.vector_search.search_documents.side_effect = mock_search_side_effect
        
        # Assess query coverage
        assessment = await boundary_service_with_mock.assess_query_coverage(query)
        
        # Verify assessment structure
        assert isinstance(assessment, dict)
        required_keys = ['covered', 'confidence', 'reason', 'suggestion', 'assessment']
        for key in required_keys:
            assert key in assessment, f"Assessment should contain '{key}'"
        
        # Verify boundary logic consistency
        assert isinstance(assessment['covered'], bool)
        assert 0 <= assessment['confidence'] <= 1
        assert isinstance(assessment['reason'], str)
        assert isinstance(assessment['assessment'], str)
        
        # Verify boundary recognition logic
        if max_score >= 0.8:
            # High scores should indicate coverage
            assert assessment['covered'] is True, "High similarity scores should indicate coverage"
            assert assessment['confidence'] >= 0.6, "High scores should have high confidence"
        elif max_score <= 0.3:
            # Low scores should indicate no coverage
            assert assessment['covered'] is False, "Low similarity scores should indicate no coverage"
            assert assessment['confidence'] <= 0.5, "Low scores should have low confidence"
        
        # Verify suggestion logic
        if not assessment['covered']:
            assert assessment['suggestion'] is not None, "Uncovered queries should have suggestions"
            assert len(assessment['suggestion']) > 0, "Suggestions should not be empty"
    
    @given(
        out_of_scope_queries=st.lists(
            st.one_of(
                st.text(min_size=10, max_size=100).map(lambda t: f"What is the latest {t}?"),
                st.text(min_size=10, max_size=100).map(lambda t: f"Current news about {t}"),
                st.text(min_size=10, max_size=100).map(lambda t: f"Real-time data for {t}"),
                st.text(min_size=10, max_size=100).map(lambda t: f"Today's update on {t}")
            ),
            min_size=1, max_size=5
        )
    )
    @settings(max_examples=20, deadline=30000)
    async def test_out_of_scope_pattern_detection(self, boundary_service_with_mock, out_of_scope_queries):
        """
        Property: For any query containing out-of-scope patterns (current, latest, real-time),
        the system should recognize it as likely outside the knowledge boundary.
        """
        # Mock empty search results for out-of-scope queries
        boundary_service_with_mock.vector_search.search_documents.return_value = []
        
        for query in out_of_scope_queries:
            assessment = await boundary_service_with_mock.assess_query_coverage(query)
            
            # Out-of-scope queries should be recognized
            assert assessment['covered'] is False, \
                f"Out-of-scope query should not be covered: {query}"
            
            # Should have low confidence
            assert assessment['confidence'] <= 0.5, \
                f"Out-of-scope query should have low confidence: {query}"
            
            # Should provide appropriate suggestion
            assert assessment['suggestion'] is not None, \
                f"Out-of-scope query should have suggestion: {query}"
            
            # Suggestion should mention the issue
            suggestion_lower = assessment['suggestion'].lower()
            assert any(keyword in suggestion_lower for keyword in [
                'current', 'real-time', 'knowledge base', 'established', 'general'
            ]), f"Suggestion should address out-of-scope nature: {assessment['suggestion']}"
    
    @given(
        confidence_levels=st.lists(
            st.floats(min_value=0.0, max_value=1.0),
            min_size=3, max_size=8
        )
    )
    @settings(max_examples=15, deadline=30000)
    async def test_confidence_level_consistency(self, boundary_service_with_mock, confidence_levels):
        """
        Property: For any set of confidence levels from search results,
        the boundary assessment should be consistent and monotonic.
        """
        query = "test query for confidence consistency"
        
        # Sort confidence levels to test monotonicity
        sorted_confidences = sorted(confidence_levels, reverse=True)
        
        assessments = []
        
        for confidence in sorted_confidences:
            # Create mock sources with specific confidence level
            mock_sources = [
                DocumentSource(
                    title="Test Document",
                    excerpt="Test content",
                    score=confidence,
                    metadata={'document_id': 'test'}
                )
            ] if confidence > 0.1 else []
            
            def mock_search_side_effect(query, max_results, score_threshold, **kwargs):
                return [s for s in mock_sources if s.score >= score_threshold]
            
            boundary_service_with_mock.vector_search.search_documents.side_effect = mock_search_side_effect
            
            assessment = await boundary_service_with_mock.assess_query_coverage(query)
            assessments.append((confidence, assessment))
        
        # Verify monotonicity: higher input confidence should not lead to lower assessment confidence
        for i in range(len(assessments) - 1):
            current_input, current_assessment = assessments[i]
            next_input, next_assessment = assessments[i + 1]
            
            if current_input > next_input:
                # Current input is higher, so assessment confidence should be >= next
                assert current_assessment['confidence'] >= next_assessment['confidence'] - 0.1, \
                    f"Higher input confidence ({current_input}) should not yield lower assessment confidence"
    
    @given(
        query_complexity=st.one_of(
            st.text(min_size=5, max_size=20),  # Simple queries
            st.text(min_size=50, max_size=200),  # Complex queries
            st.text(min_size=10, max_size=100).map(lambda t: f"What is {t} and how does {t} work?"),  # Multi-part
            st.text(min_size=10, max_size=100).map(lambda t: f"Compare {t} versus alternatives")  # Comparison
        )
    )
    @settings(max_examples=25, deadline=35000)
    async def test_query_complexity_handling(self, boundary_service_with_mock, query_complexity):
        """
        Property: For any query complexity level, the boundary service should
        provide appropriate assessment and suggestions based on complexity.
        """
        assume(query_complexity.strip() and len(query_complexity.strip()) >= 5)
        
        # Mock moderate search results
        mock_sources = [
            DocumentSource(
                title="Relevant Document",
                excerpt="Some relevant content",
                score=0.7,
                metadata={'document_id': 'relevant'}
            )
        ]
        
        boundary_service_with_mock.vector_search.search_documents.return_value = mock_sources
        
        assessment = await boundary_service_with_mock.assess_query_coverage(query_complexity)
        
        # Verify complexity assessment is included
        assert 'query_complexity' in assessment
        complexity_info = assessment['query_complexity']
        
        assert 'level' in complexity_info
        assert complexity_info['level'] in ['low', 'medium', 'high']
        assert 'word_count' in complexity_info
        assert complexity_info['word_count'] > 0
        
        # Complex queries should have appropriate suggestions
        if complexity_info['level'] == 'high':
            if not assessment['covered'] or assessment['confidence'] < 0.7:
                assert assessment['suggestion'] is not None
                # Suggestion should address complexity
                suggestion_lower = assessment['suggestion'].lower()
                assert any(keyword in suggestion_lower for keyword in [
                    'specific', 'simpler', 'break', 'parts', 'rephrase'
                ]), "Complex queries should get complexity-aware suggestions"
    
    @given(
        query=st.text(min_size=10, max_size=100)
    )
    @settings(max_examples=15, deadline=25000)
    async def test_alternative_query_generation(self, boundary_service_with_mock, query):
        """
        Property: For any query with poor coverage, the service should be able
        to generate meaningful alternative query suggestions.
        """
        assume(query.strip() and len(query.strip()) >= 10)
        
        # Generate alternative queries
        alternatives = await boundary_service_with_mock.suggest_alternative_queries(query)
        
        # Verify alternatives structure
        assert isinstance(alternatives, list)
        assert len(alternatives) <= 3, "Should not exceed maximum suggestions"
        
        for alternative in alternatives:
            assert isinstance(alternative, str)
            assert len(alternative.strip()) > 0, "Alternatives should not be empty"
            assert alternative != query, "Alternatives should be different from original"
            
            # Alternatives should be reasonable queries
            assert len(alternative) >= 5, "Alternatives should be meaningful length"
            assert not alternative.startswith("Try "), "Should be actual queries, not instructions"

# Edge case testing for boundary recognition
class TestBoundaryEdgeCases:
    """Test edge cases in boundary recognition."""
    
    @pytest.fixture
    def boundary_service(self):
        return KnowledgeBoundaryService()
    
    @given(
        empty_or_minimal=st.one_of(
            st.just(""),
            st.text(max_size=5),
            st.text(max_size=20).filter(lambda x: x.isspace() or not x.strip())
        )
    )
    @settings(max_examples=10, deadline=10000)
    async def test_edge_case_queries(self, boundary_service, empty_or_minimal):
        """
        Property: For edge case queries (empty, very short, whitespace),
        the boundary service should handle them gracefully.
        """
        # Mock the vector search to avoid actual calls
        mock_vector_search = AsyncMock()
        mock_vector_search.search_documents.return_value = []
        boundary_service.vector_search = mock_vector_search
        
        try:
            assessment = await boundary_service.assess_query_coverage(empty_or_minimal)
            
            # Should not crash and should return valid structure
            assert isinstance(assessment, dict)
            assert 'covered' in assessment
            assert 'confidence' in assessment
            
            # Edge cases should generally not be covered
            assert assessment['covered'] is False
            assert assessment['confidence'] <= 0.2
            
        except Exception as e:
            # If it raises an exception, it should be handled gracefully
            assert "assessment_error" in str(e) or isinstance(e, (ValueError, TypeError))

# Run property tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])