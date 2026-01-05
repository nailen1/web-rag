from typing import List, Dict, Any, Optional
from database.qdrant_client import vector_store
from services.text_processing import text_processing_service
from models.document import DocumentSource
from utils.logger import get_logger

logger = get_logger(__name__)

class VectorSearchService:
    """Service for vector-based document search and retrieval."""
    
    def __init__(self):
        self.vector_store = vector_store
        self.text_processor = text_processing_service
        
    async def search_documents(
        self,
        query: str,
        max_results: int = 5,
        score_threshold: float = 0.7,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[DocumentSource]:
        """Search for documents similar to the query.
        
        Args:
            query: Search query text
            max_results: Maximum number of results to return
            score_threshold: Minimum similarity score threshold
            metadata_filter: Optional metadata filter conditions
            
        Returns:
            List of DocumentSource objects with similarity scores
        """
        try:
            logger.info("Starting vector search", 
                       query_length=len(query),
                       max_results=max_results,
                       score_threshold=score_threshold)
            
            # Generate query embedding
            query_embedding = await self.text_processor.generate_query_embedding(query)
            
            # Search vector store
            search_results = await self.vector_store.search_similar(
                query_vector=query_embedding,
                limit=max_results,
                score_threshold=score_threshold,
                metadata_filter=metadata_filter
            )
            
            # Convert to DocumentSource objects
            document_sources = []
            for result in search_results:
                source = DocumentSource(
                    title=result['metadata'].get('document_title', 'Unknown Document'),
                    excerpt=self._create_excerpt(result['content'], query),
                    score=result['score'],
                    metadata={
                        'document_id': result['metadata'].get('document_id'),
                        'chunk_index': result['metadata'].get('chunk_index'),
                        'source_type': result['metadata'].get('source_type'),
                        'file_path': result['metadata'].get('file_path'),
                        'chunk_id': result['id']
                    }
                )
                document_sources.append(source)
            
            logger.info("Vector search completed", 
                       results_found=len(document_sources),
                       avg_score=sum(s.score for s in document_sources) / len(document_sources) if document_sources else 0)
            
            return document_sources
            
        except Exception as e:
            logger.error("Vector search failed", error=str(e))
            raise
    
    async def search_with_reranking(
        self,
        query: str,
        max_results: int = 5,
        initial_results: int = None,
        score_threshold: float = 0.7,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[DocumentSource]:
        """Search with reranking for improved relevance.
        
        Args:
            query: Search query text
            max_results: Final number of results to return
            initial_results: Number of initial results to retrieve for reranking
            score_threshold: Minimum similarity score threshold
            metadata_filter: Optional metadata filter conditions
            
        Returns:
            Reranked list of DocumentSource objects
        """
        if initial_results is None:
            initial_results = max_results * 2  # Retrieve 2x for reranking
        
        try:
            # Get initial results
            initial_sources = await self.search_documents(
                query=query,
                max_results=initial_results,
                score_threshold=score_threshold,
                metadata_filter=metadata_filter
            )
            
            if not initial_sources:
                return []
            
            # Simple reranking based on query term overlap
            reranked_sources = self._rerank_by_query_overlap(query, initial_sources)
            
            # Return top results
            return reranked_sources[:max_results]
            
        except Exception as e:
            logger.error("Search with reranking failed", error=str(e))
            raise
    
    def _create_excerpt(self, content: str, query: str, max_length: int = 300) -> str:
        """Create a relevant excerpt from content based on query.
        
        Args:
            content: Full content text
            query: Search query
            max_length: Maximum excerpt length
            
        Returns:
            Relevant excerpt string
        """
        if len(content) <= max_length:
            return content
        
        # Find query terms in content
        query_terms = query.lower().split()
        content_lower = content.lower()
        
        # Find the best position to start excerpt
        best_position = 0
        max_matches = 0
        
        # Check different starting positions
        for i in range(0, len(content) - max_length, 50):
            excerpt_section = content_lower[i:i + max_length]
            matches = sum(1 for term in query_terms if term in excerpt_section)
            
            if matches > max_matches:
                max_matches = matches
                best_position = i
        
        # Create excerpt
        excerpt = content[best_position:best_position + max_length]
        
        # Clean up excerpt boundaries
        if best_position > 0:
            # Find a good starting point (word boundary)
            space_index = excerpt.find(' ')
            if space_index > 0 and space_index < 50:
                excerpt = excerpt[space_index + 1:]
                excerpt = "..." + excerpt
        
        if best_position + max_length < len(content):
            # Find a good ending point (word boundary)
            last_space = excerpt.rfind(' ')
            if last_space > max_length - 50:
                excerpt = excerpt[:last_space] + "..."
        
        return excerpt.strip()
    
    def _rerank_by_query_overlap(self, query: str, sources: List[DocumentSource]) -> List[DocumentSource]:
        """Rerank sources based on query term overlap.
        
        Args:
            query: Search query
            sources: List of DocumentSource objects
            
        Returns:
            Reranked list of sources
        """
        query_terms = set(query.lower().split())
        
        def calculate_overlap_score(source: DocumentSource) -> float:
            """Calculate overlap score for a source."""
            content_terms = set(source.excerpt.lower().split())
            title_terms = set(source.title.lower().split())
            
            # Calculate term overlap
            content_overlap = len(query_terms.intersection(content_terms)) / len(query_terms)
            title_overlap = len(query_terms.intersection(title_terms)) / len(query_terms)
            
            # Combine with original similarity score
            overlap_score = (content_overlap * 0.7 + title_overlap * 0.3)
            combined_score = (source.score * 0.6 + overlap_score * 0.4)
            
            return combined_score
        
        # Calculate overlap scores and sort
        scored_sources = [(source, calculate_overlap_score(source)) for source in sources]
        scored_sources.sort(key=lambda x: x[1], reverse=True)
        
        return [source for source, _ in scored_sources]
    
    async def search_by_metadata(
        self,
        metadata_filter: Dict[str, Any],
        max_results: int = 10
    ) -> List[DocumentSource]:
        """Search documents by metadata only (no vector similarity).
        
        Args:
            metadata_filter: Metadata filter conditions
            max_results: Maximum number of results
            
        Returns:
            List of DocumentSource objects
        """
        try:
            logger.info("Starting metadata search", filter=metadata_filter)
            
            # Use a dummy query vector for metadata-only search
            dummy_vector = [0.0] * self.vector_store.vector_size
            
            search_results = await self.vector_store.search_similar(
                query_vector=dummy_vector,
                limit=max_results,
                score_threshold=0.0,  # Accept all scores for metadata search
                metadata_filter=metadata_filter
            )
            
            # Convert to DocumentSource objects
            document_sources = []
            for result in search_results:
                source = DocumentSource(
                    title=result['metadata'].get('document_title', 'Unknown Document'),
                    excerpt=result['content'][:300] + "..." if len(result['content']) > 300 else result['content'],
                    score=1.0,  # Set score to 1.0 for metadata matches
                    metadata={
                        'document_id': result['metadata'].get('document_id'),
                        'chunk_index': result['metadata'].get('chunk_index'),
                        'source_type': result['metadata'].get('source_type'),
                        'file_path': result['metadata'].get('file_path'),
                        'chunk_id': result['id']
                    }
                )
                document_sources.append(source)
            
            logger.info("Metadata search completed", results_found=len(document_sources))
            return document_sources
            
        except Exception as e:
            logger.error("Metadata search failed", error=str(e))
            raise
    
    async def get_document_statistics(self) -> Dict[str, Any]:
        """Get statistics about the document collection.
        
        Returns:
            Dictionary with collection statistics
        """
        try:
            collection_info = await self.vector_store.get_collection_info()
            
            stats = {
                'total_documents': collection_info.get('points_count', 0),
                'total_vectors': collection_info.get('vectors_count', 0),
                'collection_status': collection_info.get('status', 'unknown'),
                'vector_dimension': self.vector_store.vector_size
            }
            
            logger.info("Document statistics retrieved", **stats)
            return stats
            
        except Exception as e:
            logger.error("Failed to get document statistics", error=str(e))
            return {
                'total_documents': 0,
                'total_vectors': 0,
                'collection_status': 'error',
                'vector_dimension': self.vector_store.vector_size,
                'error': str(e)
            }

# Global vector search service instance
vector_search_service = VectorSearchService()