from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import StreamingResponse
from typing import Dict, Any, Optional
import json
import time
from models.document import QueryRequest, QueryResponse, QueryLog
from services.rag_chain import rag_chain
from services.knowledge_boundary import knowledge_boundary_service
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/query", tags=["query"])

@router.post("/simple")
async def simple_query(request: Dict[str, Any]) -> Dict[str, Any]:
    """Simple query using LangChain ChatOpenAI."""
    try:
        query = request.get("query", "")
        logger.info("Simple query request", query=query)
        
        # Use RAG chain's LLM for simple queries (without RAG context)
        try:
            # Try to use LangChain first
            from langchain_openai import ChatOpenAI
            from langchain.schema import HumanMessage
            import os
            
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                return {
                    "response": "OpenAI API key not configured",
                    "query": query,
                    "status": "error"
                }
            
            # Get model configuration from environment
            model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
            temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))
            max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "1000"))
            
            # Initialize ChatOpenAI directly with model-specific parameters
            if "gpt-5" in model or "o3" in model or "o4" in model:
                # Newer models use max_completion_tokens and may have temperature restrictions
                if "nano" in model:
                    # Nano models may only support default temperature
                    llm = ChatOpenAI(
                        model=model,
                        openai_api_key=api_key,
                        max_completion_tokens=max_tokens
                    )
                else:
                    llm = ChatOpenAI(
                        model=model,
                        temperature=temperature,
                        openai_api_key=api_key,
                        max_completion_tokens=max_tokens
                    )
            else:
                # Older models use max_tokens
                llm = ChatOpenAI(
                    model=model,
                    temperature=temperature,
                    openai_api_key=api_key,
                    max_tokens=max_tokens
                )
            
            # Create message
            messages = [HumanMessage(content=query)]
            
            # Generate response
            response = await llm.ainvoke(messages)
            
            return {
                "response": response.content,
                "query": query,
                "status": "success",
                "model_used": model
            }
            
        except Exception as langchain_error:
            logger.error("LangChain failed, using direct API", error=str(langchain_error))
            
            # Fallback to direct OpenAI API
            import requests
            import os
            import json
            
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                return {
                    "response": "OpenAI API key not configured",
                    "query": query,
                    "status": "error"
                }
            
            # Get model configuration from environment
            model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
            temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))
            max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "1000"))
            
            # OpenAI API request with model-specific parameters
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            
            # Use appropriate parameters based on model
            if "gpt-5" in model or "o3" in model or "o4" in model:
                if "nano" in model:
                    # Nano models may only support default temperature
                    data = {
                        "model": model,
                        "messages": [
                            {"role": "user", "content": query}
                        ],
                        "max_completion_tokens": max_tokens
                    }
                else:
                    data = {
                        "model": model,
                        "messages": [
                            {"role": "user", "content": query}
                        ],
                        "temperature": temperature,
                        "max_completion_tokens": max_tokens
                    }
            else:
                data = {
                    "model": model,
                    "messages": [
                        {"role": "user", "content": query}
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }
            
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=data,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                ai_response = result["choices"][0]["message"]["content"]
                
                return {
                    "response": ai_response,
                    "query": query,
                    "status": "success",
                    "model_used": model
                }
            else:
                error_msg = f"OpenAI API error: {response.status_code} - {response.text}"
                logger.error("OpenAI API failed", error=error_msg)
                return {
                    "response": f"API Error: {error_msg}",
                    "query": query,
                    "status": "error"
                }
        
    except Exception as e:
        logger.error("Simple query failed", error=str(e))
        return {
            "response": f"Error: {str(e)}",
            "query": request.get("query", ""),
            "status": "error"
        }

@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """Query documents using RAG pipeline.
    
    Args:
        request: Query request with parameters
        
    Returns:
        Query response with generated answer and sources
    """
    try:
        logger.info("Query request received", 
                   query_length=len(request.query),
                   max_results=request.max_results,
                   stream=request.stream)
        
        # Check knowledge boundary first
        boundary_check = await knowledge_boundary_service.assess_query_coverage(request.query)
        
        if not boundary_check['covered'] and boundary_check['confidence'] < 0.3:
            # Query is likely outside knowledge boundary
            return QueryResponse(
                response=f"I don't have enough information in my knowledge base to answer this question. {boundary_check['suggestion'] or ''}",
                sources=[],
                query_id=f"query_{int(time.time())}",
                processing_time=0.1
            )
        
        # Generate response using RAG chain
        response = await rag_chain.generate_response(
            query=request.query,
            max_sources=request.max_results,
            temperature=request.temperature,
            stream=False,  # Non-streaming for this endpoint
            metadata_filter=request.metadata_filter
        )
        
        # Log query for analytics
        query_log = QueryLog(
            query=request.query,
            response=response.response,
            sources_used=[source.metadata.get('document_id', '') for source in response.sources],
            processing_time=response.processing_time
        )
        
        logger.info("Query processed successfully",
                   query_id=response.query_id,
                   processing_time=response.processing_time,
                   sources_count=len(response.sources))
        
        return response
        
    except Exception as e:
        logger.error("Query processing failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

@router.post("/stream")
async def stream_query(request: QueryRequest):
    """Stream query response using RAG pipeline.
    
    Args:
        request: Query request with parameters
        
    Returns:
        Streaming response with generated tokens
    """
    try:
        logger.info("Streaming query request received", 
                   query_length=len(request.query))
        
        async def generate_stream():
            try:
                # Check knowledge boundary
                boundary_check = await knowledge_boundary_service.assess_query_coverage(request.query)
                
                if not boundary_check['covered'] and boundary_check['confidence'] < 0.3:
                    # Stream boundary message
                    boundary_message = f"I don't have enough information in my knowledge base to answer this question. {boundary_check['suggestion'] or ''}"
                    
                    # Send as server-sent events
                    yield f"data: {json.dumps({'type': 'token', 'content': boundary_message})}\n\n"
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    return
                
                # Stream response
                async for token in rag_chain.generate_streaming_response(
                    query=request.query,
                    max_sources=request.max_results,
                    temperature=request.temperature,
                    metadata_filter=request.metadata_filter
                ):
                    # Send token as server-sent event
                    yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
                
                # Send completion signal
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                
            except Exception as e:
                logger.error("Streaming query failed", error=str(e))
                yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Content-Type": "text/event-stream"
            }
        )
        
    except Exception as e:
        logger.error("Streaming setup failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Streaming failed: {str(e)}")

@router.post("/boundary-check")
async def check_knowledge_boundary(request: Dict[str, str]) -> Dict[str, Any]:
    """Check if query is within knowledge boundaries.
    
    Args:
        request: Dictionary with 'query' key
        
    Returns:
        Boundary check results
    """
    try:
        query = request.get('query', '')
        if not query:
            raise HTTPException(status_code=400, detail="Query is required")
        
        logger.info("Boundary check requested", query_length=len(query))
        
        result = await knowledge_boundary_service.assess_query_coverage(query)
        
        logger.info("Boundary check completed", 
                   covered=result['covered'],
                   confidence=result['confidence'])
        
        return result
        
    except Exception as e:
        logger.error("Boundary check failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Boundary check failed: {str(e)}")

@router.post("/suggest-alternatives")
async def suggest_alternative_queries(request: Dict[str, str]) -> Dict[str, Any]:
    """Suggest alternative queries for better coverage.
    
    Args:
        request: Dictionary with 'query' key
        
    Returns:
        Alternative query suggestions
    """
    try:
        query = request.get('query', '')
        if not query:
            raise HTTPException(status_code=400, detail="Query is required")
        
        logger.info("Alternative queries requested", query_length=len(query))
        
        alternatives = await knowledge_boundary_service.suggest_alternative_queries(query)
        
        return {
            "original_query": query,
            "alternatives": alternatives,
            "count": len(alternatives)
        }
        
    except Exception as e:
        logger.error("Alternative query generation failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Alternative generation failed: {str(e)}")

@router.get("/health")
async def query_health() -> Dict[str, str]:
    """Health check for query service.
    
    Returns:
        Health status
    """
    try:
        # Test vector store connection
        stats = await rag_chain.vector_search.get_document_statistics()
        
        return {
            "status": "healthy",
            "vector_store": "connected",
            "documents_count": str(stats.get('total_documents', 0)),
            "timestamp": str(time.time())
        }
        
    except Exception as e:
        logger.error("Query health check failed", error=str(e))
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": str(time.time())
        }

@router.get("/models")
async def get_model_info() -> Dict[str, Any]:
    """Get current model configuration.
    
    Returns:
        Current model settings
    """
    import os
    
    return {
        "chat_model": os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"),
        "embedding_model": os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002"),
        "temperature": float(os.getenv("OPENAI_TEMPERATURE", "0.7")),
        "max_tokens": int(os.getenv("OPENAI_MAX_TOKENS", "1000")),
        "available_models": {
            "chat_models": [
                {"name": "gpt-4.1-nano", "description": "GPT-4.1 nano model - ultra cost-effective", "cost": "$0.10 input, $0.40 output per 1M tokens", "recommended": True},
                {"name": "gpt-4.1-mini", "description": "Latest GPT-4.1 mini model - fast and cost-effective", "cost": "$0.40 input, $1.60 output per 1M tokens"},
                {"name": "gpt-4o-mini", "description": "Previous generation GPT-4o mini", "cost": "$0.15 input, $0.60 output per 1M tokens"},
                {"name": "chatgpt-4o-latest", "description": "Latest ChatGPT-4o model - highest quality", "cost": "$2.50 input, $10.00 output per 1M tokens"},
                {"name": "gpt-4.1", "description": "Full GPT-4.1 model - highest quality", "cost": "$2.00 input, $8.00 output per 1M tokens"}
            ],
            "embedding_models": [
                {"name": "text-embedding-ada-002", "description": "Standard embedding model", "cost": "Included in pricing"},
                {"name": "text-embedding-3-small", "description": "Newer small embedding model", "cost": "Included in pricing"},
                {"name": "text-embedding-3-large", "description": "Large embedding model for better accuracy", "cost": "Included in pricing"}
            ]
        }
    }

@router.post("/models/update")
async def update_model_config(request: Dict[str, Any]) -> Dict[str, Any]:
    """Update model configuration (for development/testing).
    
    Args:
        request: Dictionary with model configuration
        
    Returns:
        Updated configuration status
    """
    try:
        # This would typically update environment variables or config
        # For now, we'll just return what would be updated
        chat_model = request.get("chat_model")
        embedding_model = request.get("embedding_model")
        temperature = request.get("temperature")
        max_tokens = request.get("max_tokens")
        
        updates = {}
        if chat_model:
            updates["chat_model"] = chat_model
        if embedding_model:
            updates["embedding_model"] = embedding_model
        if temperature is not None:
            updates["temperature"] = float(temperature)
        if max_tokens is not None:
            updates["max_tokens"] = int(max_tokens)
        
        logger.info("Model configuration update requested", updates=updates)
        
        return {
            "status": "success",
            "message": "Model configuration would be updated (restart required)",
            "updates": updates,
            "note": "To apply changes, update environment variables and restart the service"
        }
        
    except Exception as e:
        logger.error("Model configuration update failed", error=str(e))
        return {
            "status": "error",
            "message": f"Failed to update model configuration: {str(e)}"
        }