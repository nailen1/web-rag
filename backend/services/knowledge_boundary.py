from typing import Dict, Any, List, Optional
from services.vector_search import vector_search_service
from services.text_processing import text_processing_service
from models.document import DocumentSource
from utils.logger import get_logger
import re

logger = get_logger(__name__)

class KnowledgeBoundaryService:
    """Service for detecting and handling knowledge boundary cases."""
    
    def __init__(self):
        self.vector_search = vector_search_service
        self.text_processor = text_processing_service
        
        # Confidence thresholds
        self.HIGH_CONFIDENCE_THRESHOLD = 0.8
        self.MEDIUM_CONFIDENCE_THRESHOLD = 0.6
        self.LOW_CONFIDENCE_THRESHOLD = 0.4
        
        # Common out-of-scope indicators
        self.OUT_OF_SCOPE_PATTERNS = [
            r'\b(current|latest|recent|today|now|2024|2025)\b',
            r'\b(breaking|news|update|announcement)\b',
            r'\b(personal|private|confidential)\b',
            r'\b(real[- ]?time|live|streaming)\b'
        ]
        
        logger.info("Knowledge boundary service initialized")
    
    async def assess_query_coverage(self, query: str) -> Dict[str, Any]:
        """Assess whether a query is covered by the knowledge base.
        
        Args:
            query: User query to assess
            
        Returns:
            Dictionary with coverage assessment results
        """
        try:
            logger.info("Assessing query coverage", query_length=len(query))
            
            # Step 1: Check for obvious out-of-scope patterns
            scope_check = self._check_query_scope(query)
            if not scope_check['likely_in_scope']:
                return {
                    'covered': False,
                    'confidence': 0.1,
                    'reason': 'out_of_scope_pattern',
                    'suggestion': scope_check['suggestion'],
                    'assessment': 'Query appears to be outside knowledge domain'
                }
            
            # Step 2: Perform vector search with multiple thresholds
            search_results = await self._multi_threshold_search(query)
            
            # Step 3: Analyze search results
            coverage_analysis = self._analyze_coverage(query, search_results)
            
            # Step 4: Generate response recommendation
            recommendation = self._generate_recommendation(coverage_analysis)
            
            result = {
                'covered': coverage_analysis['covered'],
                'confidence': coverage_analysis['confidence'],
                'reason': coverage_analysis['reason'],
                'suggestion': recommendation['suggestion'],
                'assessment': recommendation['assessment'],
                'sources_found': len(search_results['high_confidence']),
                'best_match_score': search_results.get('best_score', 0.0),
                'query_complexity': self._assess_query_complexity(query)
            }
            
            logger.info("Query coverage assessed", 
                       covered=result['covered'],
                       confidence=result['confidence'],
                       sources_found=result['sources_found'])
            
            return result
            
        except Exception as e:
            logger.error("Query coverage assessment failed", error=str(e))
            return {
                'covered': False,
                'confidence': 0.0,
                'reason': 'assessment_error',
                'suggestion': 'Unable to assess query coverage. Please try rephrasing.',
                'assessment': f'Error during assessment: {str(e)}'
            }
    
    def _check_query_scope(self, query: str) -> Dict[str, Any]:
        """Check if query contains out-of-scope patterns."""
        query_lower = query.lower()
        
        for pattern in self.OUT_OF_SCOPE_PATTERNS:
            if re.search(pattern, query_lower):
                return {
                    'likely_in_scope': False,
                    'suggestion': 'This query appears to ask for current or real-time information that may not be in the knowledge base. Try asking about general concepts or established information.'
                }
        
        return {
            'likely_in_scope': True,
            'suggestion': None
        }
    
    async def _multi_threshold_search(self, query: str) -> Dict[str, Any]:
        """Perform searches with multiple confidence thresholds."""
        try:
            # High confidence search
            high_conf_sources = await self.vector_search.search_documents(
                query=query,
                max_results=3,
                score_threshold=self.HIGH_CONFIDENCE_THRESHOLD
            )
            
            # Medium confidence search
            medium_conf_sources = await self.vector_search.search_documents(
                query=query,
                max_results=5,
                score_threshold=self.MEDIUM_CONFIDENCE_THRESHOLD
            )
            
            # Low confidence search
            low_conf_sources = await self.vector_search.search_documents(
                query=query,
                max_results=10,
                score_threshold=self.LOW_CONFIDENCE_THRESHOLD
            )
            
            # Calculate best score
            all_sources = high_conf_sources + medium_conf_sources + low_conf_sources
            best_score = max([s.score for s in all_sources]) if all_sources else 0.0
            
            return {
                'high_confidence': high_conf_sources,
                'medium_confidence': medium_conf_sources,
                'low_confidence': low_conf_sources,
                'best_score': best_score
            }
            
        except Exception as e:
            logger.error("Multi-threshold search failed", error=str(e))
            return {
                'high_confidence': [],
                'medium_confidence': [],
                'low_confidence': [],
                'best_score': 0.0
            }
    
    def _analyze_coverage(self, query: str, search_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze search results to determine coverage."""
        high_conf = search_results['high_confidence']
        medium_conf = search_results['medium_confidence']
        low_conf = search_results['low_confidence']
        best_score = search_results['best_score']
        
        # Determine coverage based on results
        if len(high_conf) >= 2:
            return {
                'covered': True,
                'confidence': 0.9,
                'reason': 'multiple_high_confidence_matches'
            }
        elif len(high_conf) >= 1:
            return {
                'covered': True,
                'confidence': 0.8,
                'reason': 'single_high_confidence_match'
            }
        elif len(medium_conf) >= 3:
            return {
                'covered': True,
                'confidence': 0.7,
                'reason': 'multiple_medium_confidence_matches'
            }
        elif len(medium_conf) >= 1:
            return {
                'covered': True,
                'confidence': 0.6,
                'reason': 'medium_confidence_match'
            }
        elif len(low_conf) >= 2:
            return {
                'covered': False,
                'confidence': 0.3,
                'reason': 'only_low_confidence_matches'
            }
        elif len(low_conf) >= 1:
            return {
                'covered': False,
                'confidence': 0.2,
                'reason': 'single_low_confidence_match'
            }
        else:
            return {
                'covered': False,
                'confidence': 0.1,
                'reason': 'no_relevant_matches'
            }
    
    def _generate_recommendation(self, coverage_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate recommendation based on coverage analysis."""
        covered = coverage_analysis['covered']
        confidence = coverage_analysis['confidence']
        reason = coverage_analysis['reason']
        
        if covered and confidence >= 0.8:
            return {
                'suggestion': None,  # No suggestion needed
                'assessment': 'Query is well covered by the knowledge base'
            }
        elif covered and confidence >= 0.6:
            return {
                'suggestion': 'Your question is covered, but you might get better results by being more specific.',
                'assessment': 'Query is partially covered by the knowledge base'
            }
        elif reason == 'only_low_confidence_matches':
            return {
                'suggestion': 'Your question is somewhat related to available information. Try rephrasing with different keywords or being more specific.',
                'assessment': 'Query has weak coverage in the knowledge base'
            }
        elif reason == 'single_low_confidence_match':
            return {
                'suggestion': 'There might be some related information available. Try asking about broader concepts or using different terminology.',
                'assessment': 'Query has minimal coverage in the knowledge base'
            }
        else:
            return {
                'suggestion': 'This topic doesn\'t appear to be covered in the knowledge base. Try asking about different topics or check if your question relates to the available content.',
                'assessment': 'Query is not covered by the knowledge base'
            }
    
    def _assess_query_complexity(self, query: str) -> Dict[str, Any]:
        """Assess the complexity of the query."""
        words = query.split()
        sentences = query.split('.')
        
        # Count question words
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'which']
        question_count = sum(1 for word in words if word.lower() in question_words)
        
        # Check for complex patterns
        has_multiple_questions = len([s for s in sentences if '?' in s]) > 1
        has_conditional = any(word in query.lower() for word in ['if', 'when', 'unless', 'provided'])
        has_comparison = any(word in query.lower() for word in ['compare', 'versus', 'vs', 'difference', 'better'])
        
        complexity_score = 0
        if len(words) > 20:
            complexity_score += 1
        if question_count > 1:
            complexity_score += 1
        if has_multiple_questions:
            complexity_score += 1
        if has_conditional:
            complexity_score += 1
        if has_comparison:
            complexity_score += 1
        
        if complexity_score >= 3:
            complexity = 'high'
        elif complexity_score >= 1:
            complexity = 'medium'
        else:
            complexity = 'low'
        
        return {
            'level': complexity,
            'score': complexity_score,
            'word_count': len(words),
            'question_count': question_count,
            'has_multiple_questions': has_multiple_questions,
            'has_conditional': has_conditional,
            'has_comparison': has_comparison
        }
    
    async def suggest_alternative_queries(self, original_query: str, max_suggestions: int = 3) -> List[str]:
        """Suggest alternative queries that might be better covered.
        
        Args:
            original_query: Original query that had poor coverage
            max_suggestions: Maximum number of suggestions to return
            
        Returns:
            List of suggested alternative queries
        """
        try:
            # Extract key terms from original query
            key_terms = self._extract_key_terms(original_query)
            
            # Generate variations
            suggestions = []
            
            # Broader queries
            if len(key_terms) > 2:
                broader_query = f"What is {' and '.join(key_terms[:2])}?"
                suggestions.append(broader_query)
            
            # Concept-based queries
            for term in key_terms[:2]:
                concept_query = f"Explain {term}"
                suggestions.append(concept_query)
            
            # Definition queries
            if key_terms:
                definition_query = f"What does {key_terms[0]} mean?"
                suggestions.append(definition_query)
            
            # Remove duplicates and limit
            unique_suggestions = list(dict.fromkeys(suggestions))
            return unique_suggestions[:max_suggestions]
            
        except Exception as e:
            logger.error("Failed to generate alternative queries", error=str(e))
            return [
                "Try asking about general concepts",
                "Use simpler terminology",
                "Break your question into smaller parts"
            ]
    
    def _extract_key_terms(self, query: str) -> List[str]:
        """Extract key terms from query."""
        # Remove common stop words and question words
        stop_words = {
            'what', 'how', 'why', 'when', 'where', 'who', 'which', 'is', 'are', 'was', 'were',
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before', 'after',
            'above', 'below', 'between', 'among', 'can', 'could', 'should', 'would', 'will'
        }
        
        words = re.findall(r'\b\w+\b', query.lower())
        key_terms = [word for word in words if word not in stop_words and len(word) > 2]
        
        return key_terms[:5]  # Return top 5 key terms

# Global knowledge boundary service instance
knowledge_boundary_service = KnowledgeBoundaryService()