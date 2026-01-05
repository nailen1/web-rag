from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from typing import Dict, Any, List
import json
import asyncio
import time
from models.document import QueryRequest
from services.rag_chain import rag_chain
from services.knowledge_boundary import knowledge_boundary_service
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/ws", tags=["websocket"])

class ConnectionManager:
    """Manage WebSocket connections."""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        """Accept and store WebSocket connection."""
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info("WebSocket connection established", 
                   total_connections=len(self.active_connections))
    
    def disconnect(self, websocket: WebSocket):
        """Remove WebSocket connection."""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info("WebSocket connection closed", 
                   total_connections=len(self.active_connections))
    
    async def send_personal_message(self, message: str, websocket: WebSocket):
        """Send message to specific WebSocket."""
        try:
            await websocket.send_text(message)
        except Exception as e:
            logger.error("Failed to send WebSocket message", error=str(e))
    
    async def broadcast(self, message: str):
        """Broadcast message to all connected WebSockets."""
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.error("Failed to broadcast message", error=str(e))
                disconnected.append(connection)
        
        # Remove disconnected connections
        for connection in disconnected:
            self.disconnect(connection)

# Global connection manager
manager = ConnectionManager()

@router.websocket("/chat")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint for real-time chat with RAG system.
    
    Message format:
    {
        "type": "query",
        "data": {
            "query": "user question",
            "max_results": 5,
            "temperature": 0.7,
            "metadata_filter": {}
        }
    }
    
    Response format:
    {
        "type": "token|sources|done|error",
        "data": "content or data"
    }
    """
    await manager.connect(websocket)
    
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            
            try:
                message = json.loads(data)
                message_type = message.get("type")
                message_data = message.get("data", {})
                
                if message_type == "query":
                    await handle_query_message(websocket, message_data)
                elif message_type == "ping":
                    await send_message(websocket, "pong", {"timestamp": time.time()})
                else:
                    await send_message(websocket, "error", {"message": f"Unknown message type: {message_type}"})
                    
            except json.JSONDecodeError:
                await send_message(websocket, "error", {"message": "Invalid JSON format"})
            except Exception as e:
                logger.error("WebSocket message processing failed", error=str(e))
                await send_message(websocket, "error", {"message": str(e)})
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error("WebSocket error", error=str(e))
        manager.disconnect(websocket)

async def handle_query_message(websocket: WebSocket, data: Dict[str, Any]):
    """Handle query message from WebSocket client."""
    try:
        # Extract query parameters
        query = data.get("query", "")
        max_results = data.get("max_results", 5)
        temperature = data.get("temperature", 0.7)
        metadata_filter = data.get("metadata_filter")
        
        if not query:
            await send_message(websocket, "error", {"message": "Query is required"})
            return
        
        logger.info("WebSocket query received", query_length=len(query))
        
        # Send query acknowledgment
        await send_message(websocket, "query_received", {
            "query": query,
            "timestamp": time.time()
        })
        
        # Check knowledge boundary
        boundary_check = await knowledge_boundary_service.assess_query_coverage(query)
        
        if not boundary_check['covered'] and boundary_check['confidence'] < 0.3:
            # Send boundary message
            boundary_message = f"I don't have enough information in my knowledge base to answer this question. {boundary_check['suggestion'] or ''}"
            await send_message(websocket, "token", {"content": boundary_message})
            await send_message(websocket, "done", {"sources": [], "processing_time": 0.1})
            return
        
        # Get sources first (for sending to client)
        sources = await rag_chain.vector_search.search_with_reranking(
            query=query,
            max_results=max_results,
            metadata_filter=metadata_filter
        )
        
        # Send sources to client
        sources_data = [
            {
                "title": source.title,
                "excerpt": source.excerpt,
                "score": source.score,
                "metadata": source.metadata
            }
            for source in sources
        ]
        await send_message(websocket, "sources", {"sources": sources_data})
        
        # Stream response tokens
        start_time = time.time()
        token_count = 0
        
        async for token in rag_chain.generate_streaming_response(
            query=query,
            max_sources=max_results,
            temperature=temperature,
            metadata_filter=metadata_filter
        ):
            await send_message(websocket, "token", {"content": token})
            token_count += 1
            
            # Add small delay to prevent overwhelming the client
            if token_count % 10 == 0:
                await asyncio.sleep(0.01)
        
        processing_time = time.time() - start_time
        
        # Send completion message
        await send_message(websocket, "done", {
            "processing_time": processing_time,
            "token_count": token_count,
            "sources_count": len(sources)
        })
        
        logger.info("WebSocket query completed", 
                   processing_time=processing_time,
                   token_count=token_count)
        
    except Exception as e:
        logger.error("WebSocket query handling failed", error=str(e))
        await send_message(websocket, "error", {"message": str(e)})

async def send_message(websocket: WebSocket, message_type: str, data: Any):
    """Send structured message to WebSocket client."""
    message = {
        "type": message_type,
        "data": data,
        "timestamp": time.time()
    }
    
    try:
        await websocket.send_text(json.dumps(message))
    except Exception as e:
        logger.error("Failed to send WebSocket message", 
                    message_type=message_type, 
                    error=str(e))

@router.websocket("/status")
async def websocket_status(websocket: WebSocket):
    """WebSocket endpoint for system status updates."""
    await manager.connect(websocket)
    
    try:
        # Send initial status
        await send_status_update(websocket)
        
        # Send periodic status updates
        while True:
            await asyncio.sleep(30)  # Update every 30 seconds
            await send_status_update(websocket)
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error("Status WebSocket error", error=str(e))
        manager.disconnect(websocket)

async def send_status_update(websocket: WebSocket):
    """Send system status update."""
    try:
        # Get system statistics
        stats = await rag_chain.vector_search.get_document_statistics()
        
        status_data = {
            "system_status": "healthy",
            "vector_store": {
                "status": "connected",
                "documents": stats.get('total_documents', 0),
                "vectors": stats.get('total_vectors', 0)
            },
            "active_connections": len(manager.active_connections),
            "timestamp": time.time()
        }
        
        await send_message(websocket, "status_update", status_data)
        
    except Exception as e:
        logger.error("Failed to send status update", error=str(e))
        await send_message(websocket, "error", {"message": "Status update failed"})