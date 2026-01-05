from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Query
from typing import List, Dict, Any, Optional
import time
from datetime import datetime
from pydantic import BaseModel
from models.document import (
    Document, DocumentProcessingResponse, DocumentUploadRequest,
    ProcessingStatus
)
from services.file_upload import file_upload_service
from services.text_processing import text_processing_service
from database.qdrant_client import vector_store
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

# Knowledge Base Models
class DocumentChunkInfo(BaseModel):
    id: str
    content: str
    embedding_preview: List[float]  # First 10 dimensions for display
    source: str
    file_path: str
    created_at: str
    document_title: str
    chunk_index: int
    embedding_dimensions: int
    score: Optional[float] = None

class PaginationInfo(BaseModel):
    current_page: int
    total_pages: int
    page_size: int
    total_items: int

class KnowledgeBaseListResponse(BaseModel):
    chunks: List[DocumentChunkInfo]
    pagination: PaginationInfo
    total_count: int

@router.post("/upload", response_model=List[DocumentProcessingResponse])
async def upload_documents(
    files: List[UploadFile] = File(...),
    metadata: Optional[str] = None
) -> List[DocumentProcessingResponse]:
    """Upload and process documents.
    
    Args:
        files: List of files to upload
        metadata: Optional JSON string with metadata
        
    Returns:
        List of processing responses
    """
    try:
        logger.info("Document upload started", file_count=len(files))
        
        # Parse metadata if provided
        parsed_metadata = {}
        if metadata:
            import json
            try:
                parsed_metadata = json.loads(metadata)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid metadata JSON")
        
        # Upload files
        documents = await file_upload_service.upload_files(files, parsed_metadata)
        
        # Process documents and generate embeddings
        responses = []
        for document in documents:
            try:
                # Process document (chunking and embedding)
                processed_doc = await text_processing_service.process_document(document)
                
                # Store in vector database
                if processed_doc.chunks:
                    # Prepare documents for vector store
                    vector_docs = []
                    for chunk in processed_doc.chunks:
                        if chunk.embedding:
                            vector_docs.append({
                                'content': chunk.content,
                                'embedding': chunk.embedding,
                                'metadata': {
                                    'document_id': chunk.metadata.document_id,
                                    'document_title': chunk.metadata.document_title,
                                    'chunk_index': chunk.metadata.chunk_index,
                                    'source_type': chunk.metadata.source_type,
                                    'file_path': chunk.metadata.file_path,
                                    'created_at': chunk.metadata.created_at.isoformat()
                                }
                            })
                    
                    # Add to vector store
                    if vector_docs:
                        await vector_store.add_documents(vector_docs)
                
                response = DocumentProcessingResponse(
                    document_id=processed_doc.id,
                    status=ProcessingStatus.COMPLETED,
                    chunks_created=len(processed_doc.chunks),
                    embeddings_generated=len(processed_doc.get_chunks_with_embeddings()),
                    message="Document processed successfully"
                )
                
            except Exception as e:
                logger.error("Document processing failed", 
                           document_id=document.id, 
                           error=str(e))
                
                response = DocumentProcessingResponse(
                    document_id=document.id,
                    status=ProcessingStatus.FAILED,
                    chunks_created=0,
                    embeddings_generated=0,
                    message=f"Processing failed: {str(e)}"
                )
            
            responses.append(response)
        
        logger.info("Document upload completed", 
                   total_files=len(files),
                   successful=len([r for r in responses if r.status == ProcessingStatus.COMPLETED]))
        
        return responses
        
    except Exception as e:
        logger.error("Document upload failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@router.get("/knowledge-base/{chunk_id}", response_model=DocumentChunkInfo)
async def get_knowledge_base_chunk(chunk_id: str) -> DocumentChunkInfo:
    """Get a specific knowledge base chunk with full embedding.
    
    Args:
        chunk_id: Chunk identifier
        
    Returns:
        Complete document chunk information including full embedding
    """
    try:
        logger.info("Knowledge base chunk requested", chunk_id=chunk_id)
        
        # Get the specific point from the collection
        points = await vector_store.get_points_by_ids([chunk_id])
        
        if not points:
            raise HTTPException(status_code=404, detail=f"Chunk {chunk_id} not found")
        
        point = points[0]
        metadata = point.get("metadata", {})
        embedding = point.get("embedding", [])
        
        chunk_info = DocumentChunkInfo(
            id=point["id"],
            content=point.get("content", ""),
            embedding_preview=embedding,  # Return full embedding for this endpoint
            source=metadata.get("source_type", "unknown"),
            file_path=metadata.get("file_path", ""),
            created_at=metadata.get("created_at", ""),
            document_title=metadata.get("document_title", ""),
            chunk_index=metadata.get("chunk_index", 0),
            embedding_dimensions=len(embedding),
            score=point.get("score")
        )
        
        logger.info("Knowledge base chunk retrieved", chunk_id=chunk_id)
        return chunk_info
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get knowledge base chunk", chunk_id=chunk_id, error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to get chunk: {str(e)}")

@router.get("/knowledge-base", response_model=KnowledgeBaseListResponse)
async def list_knowledge_base(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=100, description="Items per page"),
    search: Optional[str] = Query(None, description="Search in content"),
    source_filter: Optional[str] = Query(None, description="Filter by source")
) -> KnowledgeBaseListResponse:
    """List knowledge base chunks with pagination and filtering.
    
    Args:
        page: Page number (1-based)
        page_size: Number of items per page
        search: Optional search term to filter content
        source_filter: Optional source filter
        
    Returns:
        Paginated list of document chunks
    """
    try:
        logger.info("Knowledge base listing requested", 
                   page=page, 
                   page_size=page_size,
                   search=search,
                   source_filter=source_filter)
        
        # Calculate offset
        offset = (page - 1) * page_size
        
        if search:
            # Vector search for semantic similarity
            from services.text_processing import text_processing_service
            
            # Generate embedding for search query
            search_embedding = await text_processing_service.generate_query_embedding(search)
            
            if search_embedding:
                # Perform vector search
                search_results = await vector_store.search_similar(
                    query_vector=search_embedding,
                    limit=page_size * 10,  # Get more results for pagination
                    score_threshold=0.3,  # Lower threshold for broader results
                    metadata_filter={"source_type": source_filter} if source_filter else None
                )
                
                # Convert search results to chunks
                chunks = []
                for result in search_results[offset:offset + page_size]:
                    metadata = result.get("metadata", {})
                    
                    chunk_info = DocumentChunkInfo(
                        id=result["id"],
                        content=result.get("content", ""),
                        embedding_preview=[],  # Will be loaded separately if needed
                        source=metadata.get("source_type", "unknown"),
                        file_path=metadata.get("file_path", ""),
                        created_at=metadata.get("created_at", ""),
                        document_title=metadata.get("document_title", ""),
                        chunk_index=metadata.get("chunk_index", 0),
                        embedding_dimensions=1536,  # OpenAI embedding dimension
                        score=result.get("score")
                    )
                    chunks.append(chunk_info)
                
                # Calculate pagination for search results
                total_items = len(search_results)
                total_pages = (total_items + page_size - 1) // page_size
                
                pagination = PaginationInfo(
                    current_page=page,
                    total_pages=total_pages,
                    page_size=page_size,
                    total_items=total_items
                )
                
                response = KnowledgeBaseListResponse(
                    chunks=chunks,
                    pagination=pagination,
                    total_count=total_items
                )
                
                logger.info("Vector search completed", 
                           query=search,
                           total_results=total_items,
                           page_results=len(chunks))
                
                return response
            else:
                logger.warning("Failed to generate embedding for search query", query=search)
                # Fall back to empty results
                return KnowledgeBaseListResponse(
                    chunks=[],
                    pagination=PaginationInfo(
                        current_page=page,
                        total_pages=0,
                        page_size=page_size,
                        total_items=0
                    ),
                    total_count=0
                )
        
        # Regular listing without search
        all_points = await vector_store.get_all_points(
            limit=1000,  # Get a reasonable batch
            offset=0
        )
        
        # Apply source filter if provided
        filtered_points = all_points
        if source_filter:
            filtered_points = [
                point for point in filtered_points
                if point.get("metadata", {}).get("source_type") == source_filter
            ]
        
        # Calculate pagination
        total_items = len(filtered_points)
        total_pages = (total_items + page_size - 1) // page_size
        
        # Apply pagination
        start_idx = offset
        end_idx = start_idx + page_size
        page_points = filtered_points[start_idx:end_idx]
        
        # Convert to response format
        chunks = []
        for point in page_points:
            metadata = point.get("metadata", {})
            embedding = point.get("embedding", [])
            
            chunk_info = DocumentChunkInfo(
                id=point["id"],
                content=point.get("content", ""),
                embedding_preview=embedding[:10] if embedding else [],
                source=metadata.get("source_type", "unknown"),
                file_path=metadata.get("file_path", ""),
                created_at=metadata.get("created_at", ""),
                document_title=metadata.get("document_title", ""),
                chunk_index=metadata.get("chunk_index", 0),
                embedding_dimensions=len(embedding),
                score=point.get("score")
            )
            chunks.append(chunk_info)
        
        pagination = PaginationInfo(
            current_page=page,
            total_pages=total_pages,
            page_size=page_size,
            total_items=total_items
        )
        
        response = KnowledgeBaseListResponse(
            chunks=chunks,
            pagination=pagination,
            total_count=total_items
        )
        
        logger.info("Knowledge base listing completed", 
                   total_items=total_items,
                   page_items=len(chunks))
        
        return response
        
    except Exception as e:
        logger.error("Failed to list knowledge base", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to list knowledge base: {str(e)}")

@router.get("/stats/collection")
async def get_collection_stats() -> Dict[str, Any]:
    """Get vector collection statistics.
    
    Returns:
        Collection statistics
    """
    try:
        stats = await vector_store.get_collection_info()
        return {
            "collection_stats": stats,
            "timestamp": time.time()
        }
        
    except Exception as e:
        logger.error("Failed to get collection stats", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")

@router.get("/", response_model=Dict[str, Any])
async def list_documents(
    limit: int = 10,
    offset: int = 0,
    status: Optional[ProcessingStatus] = None
) -> Dict[str, Any]:
    """List documents with pagination.
    
    Args:
        limit: Maximum number of documents to return
        offset: Number of documents to skip
        status: Filter by processing status
        
    Returns:
        Dictionary with documents and pagination info
    """
    try:
        # Get collection statistics
        stats = await vector_store.get_collection_info()
        
        # For now, return basic statistics
        # In a full implementation, you'd query a document database
        return {
            "documents": [],  # Would contain actual document list
            "total": stats.get('points_count', 0),
            "limit": limit,
            "offset": offset,
            "status_filter": status.value if status else None,
            "collection_stats": stats
        }
        
    except Exception as e:
        logger.error("Failed to list documents", error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {str(e)}")

@router.get("/{document_id}", response_model=Dict[str, Any])
async def get_document(document_id: str) -> Dict[str, Any]:
    """Get document by ID.
    
    Args:
        document_id: Document identifier
        
    Returns:
        Document information
    """
    try:
        # In a full implementation, you'd query the document database
        # For now, return basic info
        return {
            "document_id": document_id,
            "message": "Document retrieval not fully implemented",
            "note": "This would return full document details in a complete implementation"
        }
        
    except Exception as e:
        logger.error("Failed to get document", document_id=document_id, error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to get document: {str(e)}")

@router.delete("/{document_id}")
async def delete_document(document_id: str) -> Dict[str, str]:
    """Delete document by ID.
    
    Args:
        document_id: Document identifier
        
    Returns:
        Deletion confirmation
    """
    try:
        # In a full implementation, you'd:
        # 1. Find all chunks for the document
        # 2. Delete from vector store
        # 3. Delete from document database
        # 4. Delete physical file
        
        logger.info("Document deletion requested", document_id=document_id)
        
        return {
            "message": f"Document {document_id} deletion initiated",
            "note": "Full deletion implementation would remove from all stores"
        }
        
    except Exception as e:
        logger.error("Failed to delete document", document_id=document_id, error=str(e))
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")