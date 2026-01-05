from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from typing import List, Optional, Dict, Any
import uuid
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

class QdrantVectorStore:
    """Qdrant vector database client for RAG system."""
    
    def __init__(self):
        self.client = None
        self.collection_name = "documents"
        self.vector_size = 1536  # OpenAI text-embedding-3-small dimension
        
    async def connect(self) -> None:
        """Initialize connection to Qdrant database."""
        try:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key if settings.qdrant_api_key else None,
                timeout=30
            )
            
            # Test connection
            collections = self.client.get_collections()
            logger.info("Connected to Qdrant successfully", collections_count=len(collections.collections))
            
            # Create collection if it doesn't exist
            await self._ensure_collection_exists()
            
        except Exception as e:
            logger.error("Failed to connect to Qdrant", error=str(e))
            raise
    
    async def _ensure_collection_exists(self) -> None:
        """Create collection if it doesn't exist."""
        try:
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                logger.info("Creating new collection", collection_name=self.collection_name)
                
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE
                    )
                )
                
                logger.info("Collection created successfully", collection_name=self.collection_name)
            else:
                logger.info("Collection already exists", collection_name=self.collection_name)
                
        except Exception as e:
            logger.error("Failed to ensure collection exists", error=str(e))
            raise
    
    async def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Add documents to the vector store.
        
        Args:
            documents: List of documents with 'content', 'embedding', and 'metadata'
            
        Returns:
            List of document IDs
        """
        if not self.client:
            raise RuntimeError("Qdrant client not connected")
        
        points = []
        document_ids = []
        
        for doc in documents:
            doc_id = str(uuid.uuid4())
            document_ids.append(doc_id)
            
            point = PointStruct(
                id=doc_id,
                vector=doc["embedding"],
                payload={
                    "content": doc["content"],
                    "metadata": doc.get("metadata", {})
                }
            )
            points.append(point)
        
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            logger.info("Documents added to vector store", count=len(documents))
            return document_ids
            
        except Exception as e:
            logger.error("Failed to add documents to vector store", error=str(e))
            raise
    
    async def search_similar(
        self, 
        query_vector: List[float], 
        limit: int = 5,
        score_threshold: float = 0.7,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents.
        
        Args:
            query_vector: Query embedding vector
            limit: Maximum number of results
            score_threshold: Minimum similarity score
            metadata_filter: Optional metadata filter
            
        Returns:
            List of similar documents with scores
        """
        if not self.client:
            raise RuntimeError("Qdrant client not connected")
        
        try:
            # Build filter if provided
            query_filter = None
            if metadata_filter:
                query_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key=f"metadata.{key}",
                            match=models.MatchValue(value=value)
                        )
                        for key, value in metadata_filter.items()
                    ]
                )
            
            search_result = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=limit,
                score_threshold=score_threshold
            )
            
            results = []
            for scored_point in search_result:
                results.append({
                    "id": scored_point.id,
                    "score": scored_point.score,
                    "content": scored_point.payload["content"],
                    "metadata": scored_point.payload.get("metadata", {})
                })
            
            logger.info("Vector search completed", results_count=len(results))
            return results
            
        except Exception as e:
            logger.error("Failed to search vector store", error=str(e))
            raise
    
    async def delete_documents(self, document_ids: List[str]) -> None:
        """Delete documents from vector store."""
        if not self.client:
            raise RuntimeError("Qdrant client not connected")
        
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(
                    points=document_ids
                )
            )
            
            logger.info("Documents deleted from vector store", count=len(document_ids))
            
        except Exception as e:
            logger.error("Failed to delete documents from vector store", error=str(e))
            raise
    
    async def get_collection_info(self) -> Dict[str, Any]:
        """Get collection information."""
        if not self.client:
            raise RuntimeError("Qdrant client not connected")
        
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "name": info.config.params.vectors.size,
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "status": info.status
            }
            
        except Exception as e:
            logger.error("Failed to get collection info", error=str(e))
            raise
    
    async def get_points_by_ids(self, point_ids: List[str]) -> List[Dict[str, Any]]:
        """Get specific points by their IDs.
        
        Args:
            point_ids: List of point IDs to retrieve
            
        Returns:
            List of points with content, metadata, and embeddings
        """
        if not self.client:
            raise RuntimeError("Qdrant client not connected")
        
        try:
            points = self.client.retrieve(
                collection_name=self.collection_name,
                ids=point_ids,
                with_payload=True,
                with_vectors=True
            )
            
            results = []
            for point in points:
                result = {
                    "id": str(point.id),
                    "content": point.payload.get("content", ""),
                    "metadata": point.payload.get("metadata", {}),
                    "embedding": point.vector if hasattr(point, 'vector') else []
                }
                results.append(result)
            
            logger.info("Retrieved specific points", 
                       count=len(results),
                       requested=len(point_ids))
            
            return results
            
        except Exception as e:
            logger.error("Failed to get points by IDs", error=str(e))
            raise

    async def get_all_points(
        self, 
        limit: int = 100, 
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Get all points from the collection with pagination.
        
        Args:
            limit: Maximum number of points to return
            offset: Number of points to skip
            
        Returns:
            List of points with content, metadata, and embeddings
        """
        if not self.client:
            raise RuntimeError("Qdrant client not connected")
        
        try:
            # Scroll through all points in the collection
            points, next_page_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=True
            )
            
            results = []
            for point in points:
                result = {
                    "id": str(point.id),
                    "content": point.payload.get("content", ""),
                    "metadata": point.payload.get("metadata", {}),
                    "embedding": point.vector if hasattr(point, 'vector') else []
                }
                results.append(result)
            
            logger.info("Retrieved points from collection", 
                       count=len(results),
                       offset=offset,
                       limit=limit)
            
            return results
            
        except Exception as e:
            logger.error("Failed to get all points", error=str(e))
            raise

# Global vector store instance
vector_store = QdrantVectorStore()