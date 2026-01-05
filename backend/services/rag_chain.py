from typing import List, Dict, Any, Optional, AsyncIterator
import asyncio
import time
import os
from services.vector_search import vector_search_service
from models.document import DocumentSource, QueryResponse
from config import settings
from utils.logger import get_logger

# Import LangChain components
try:
    from langchain_openai import ChatOpenAI
    from langchain.schema import BaseMessage, HumanMessage, SystemMessage
    from langchain.callbacks.base import AsyncCallbackHandler
    LANGCHAIN_AVAILABLE = True
except ImportError:
    # Fallback to direct OpenAI API if LangChain import fails
    LANGCHAIN_AVAILABLE = False

logger = get_logger(__name__)

class StreamingCallbackHandler(AsyncCallbackHandler):
    """Callback handler for streaming responses."""
    
    def __init__(self):
        self.tokens = []
        self.is_streaming = False
    
    async def on_llm_new_token(self, token: str, **kwargs) -> None:
        """Handle new token from LLM."""
        self.tokens.append(token)
        self.is_streaming = True

class RAGChain:
    """RAG (Retrieval-Augmented Generation) chain implementation."""
    
    def __init__(self):
        # Initialize LLM lazily to avoid startup issues
        self._llm = None
        
        self.vector_search = vector_search_service
        
        # System prompt for RAG responses
        self.system_prompt = """You are a helpful AI assistant that answers questions based on the provided context documents. 

Instructions:
1. Use ONLY the information provided in the context documents to answer questions
2. If the context doesn't contain enough information to answer the question, clearly state that you cannot answer based on the available information
3. Cite the relevant sources when providing information
4. Be concise but comprehensive in your responses
5. If multiple sources provide conflicting information, acknowledge this and present both perspectives
6. Maintain a helpful and professional tone

Context Documents:
{context}

Question: {question}

Please provide a well-structured answer based on the context above."""
        
        logger.info("RAG chain initialized")
    
    @property
    def llm(self):
        """Lazy initialization of LLM."""
        if self._llm is None:
            try:
                if not LANGCHAIN_AVAILABLE:
                    raise ImportError("LangChain OpenAI not available")
                
                # Get OpenAI configuration from settings
                api_key = os.getenv("OPENAI_API_KEY")
                model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
                temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))
                max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "1000"))
                
                if not api_key:
                    raise ValueError("OPENAI_API_KEY environment variable not set")
                
                # Initialize ChatOpenAI with configuration from environment
                if "gpt-5" in model or "o3" in model or "o4" in model:
                    # Newer models use max_completion_tokens
                    self._llm = ChatOpenAI(
                        model=model,
                        temperature=temperature,
                        openai_api_key=api_key,
                        streaming=True,
                        max_completion_tokens=max_tokens
                    )
                else:
                    # Older models use max_tokens
                    self._llm = ChatOpenAI(
                        model=model,
                        temperature=temperature,
                        openai_api_key=api_key,
                        streaming=True,
                        max_tokens=max_tokens
                    )
                logger.info("ChatOpenAI initialized successfully", 
                           model=model, 
                           temperature=temperature, 
                           max_tokens=max_tokens)
            except Exception as e:
                logger.error(f"Failed to initialize ChatOpenAI: {e}")
                # Set to None so we can use fallback
                self._llm = None
                raise
        return self._llm
    
    async def generate_response(
        self,
        query: str,
        max_sources: int = 5,
        temperature: float = 0.7,
        stream: bool = True,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> QueryResponse:
        """Generate a response using RAG pipeline.
        
        Args:
            query: User question
            max_sources: Maximum number of source documents to retrieve
            temperature: LLM temperature setting
            stream: Whether to use streaming response
            metadata_filter: Optional metadata filter for document search
            
        Returns:
            QueryResponse with generated answer and sources
        """
        start_time = time.time()
        
        try:
            logger.info("Starting RAG response generation", 
                       query_length=len(query),
                       max_sources=max_sources)
            
            # Step 1: Retrieve relevant documents
            sources = await self._retrieve_documents(query, max_sources, metadata_filter)
            
            if not sources:
                return await self._handle_no_sources(query, start_time)
            
            # Step 2: Generate response using retrieved context
            if stream:
                response_text = await self._generate_streaming_response(
                    query, sources, temperature
                )
            else:
                response_text = await self._generate_response(
                    query, sources, temperature
                )
            
            processing_time = time.time() - start_time
            
            # Create response object
            response = QueryResponse(
                response=response_text,
                sources=sources,
                query_id=f"query_{int(time.time())}",
                processing_time=processing_time
            )
            
            logger.info("RAG response generated successfully",
                       processing_time=processing_time,
                       sources_used=len(sources),
                       response_length=len(response_text))
            
            return response
            
        except Exception as e:
            logger.error("RAG response generation failed", error=str(e))
            raise
    
    async def generate_streaming_response(
        self,
        query: str,
        max_sources: int = 5,
        temperature: float = 0.7,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> AsyncIterator[str]:
        """Generate streaming response using RAG pipeline.
        
        Args:
            query: User question
            max_sources: Maximum number of source documents
            temperature: LLM temperature
            metadata_filter: Optional metadata filter
            
        Yields:
            Response tokens as they are generated
        """
        try:
            logger.info("Starting streaming RAG response", query_length=len(query))
            
            # Retrieve documents
            sources = await self._retrieve_documents(query, max_sources, metadata_filter)
            
            if not sources:
                yield "I don't have enough information in my knowledge base to answer this question. Please try rephrasing your question or ask about a different topic."
                return
            
            # Prepare context and messages
            context = self._prepare_context(sources)
            messages = self._prepare_messages(query, context)
            
            # Stream response
            async for chunk in self.llm.astream(messages):
                if chunk.content:
                    yield chunk.content
            
        except Exception as e:
            logger.error("Streaming RAG response failed", error=str(e))
            yield f"I encountered an error while processing your question: {str(e)}"
    
    async def _retrieve_documents(
        self,
        query: str,
        max_sources: int,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[DocumentSource]:
        """Retrieve relevant documents for the query."""
        try:
            sources = await self.vector_search.search_with_reranking(
                query=query,
                max_results=max_sources,
                metadata_filter=metadata_filter
            )
            
            logger.info("Documents retrieved", count=len(sources))
            return sources
            
        except Exception as e:
            logger.error("Document retrieval failed", error=str(e))
            return []
    
    async def _generate_response(
        self,
        query: str,
        sources: List[DocumentSource],
        temperature: float
    ) -> str:
        """Generate non-streaming response."""
        try:
            # Try LangChain first
            if LANGCHAIN_AVAILABLE and self._llm is not None:
                # Prepare context and messages
                context = self._prepare_context(sources)
                messages = self._prepare_messages(query, context)
                
                # Get model configuration from environment
                model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
                max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "1000"))
                
                # Create a new LLM instance with the specified temperature
                if "gpt-5" in model or "o3" in model or "o4" in model:
                    # Newer models use max_completion_tokens
                    llm = ChatOpenAI(
                        model=model,
                        temperature=temperature,
                        openai_api_key=os.getenv("OPENAI_API_KEY"),
                        max_completion_tokens=max_tokens
                    )
                else:
                    # Older models use max_tokens
                    llm = ChatOpenAI(
                        model=model,
                        temperature=temperature,
                        openai_api_key=os.getenv("OPENAI_API_KEY"),
                        max_tokens=max_tokens
                    )
                
                # Generate response using LangChain
                response = await llm.ainvoke(messages)
                return response.content
            else:
                # Fallback to direct OpenAI API
                return await self._generate_response_direct_api(query, sources, temperature)
                
        except Exception as e:
            logger.error("LangChain response generation failed, trying direct API", error=str(e))
            # Fallback to direct API
            return await self._generate_response_direct_api(query, sources, temperature)
    
    async def _generate_response_direct_api(
        self,
        query: str,
        sources: List[DocumentSource],
        temperature: float
    ) -> str:
        """Generate response using direct OpenAI API as fallback."""
        try:
            import requests
            
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not configured")
            
            # Get model configuration from environment
            model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini")
            max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "1000"))
            
            # Prepare context
            context = self._prepare_context(sources)
            
            # Create prompt
            prompt = f"""You are a helpful AI assistant that answers questions based on the provided context documents.

Context Documents:
{context}

Question: {query}

Please provide a well-structured answer based on the context above. If the context doesn't contain enough information, clearly state that you cannot answer based on the available information."""
            
            # OpenAI API request with model-specific parameters
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            
            # Use appropriate token parameter based on model
            if "gpt-5" in model or "o3" in model or "o4" in model:
                data = {
                    "model": model,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": temperature,
                    "max_completion_tokens": max_tokens
                }
            else:
                data = {
                    "model": model,
                    "messages": [
                        {"role": "user", "content": prompt}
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
                return result["choices"][0]["message"]["content"]
            else:
                error_msg = f"OpenAI API error: {response.status_code} - {response.text}"
                logger.error("Direct OpenAI API failed", error=error_msg)
                raise Exception(error_msg)
                
        except Exception as e:
            logger.error("Direct API response generation failed", error=str(e))
            raise
    
    async def _generate_streaming_response(
        self,
        query: str,
        sources: List[DocumentSource],
        temperature: float
    ) -> str:
        """Generate streaming response and collect full text."""
        try:
            # Update LLM temperature
            self.llm.temperature = temperature
            
            # Prepare context and messages
            context = self._prepare_context(sources)
            messages = self._prepare_messages(query, context)
            
            # Collect streaming response
            response_parts = []
            async for chunk in self.llm.astream(messages):
                if chunk.content:
                    response_parts.append(chunk.content)
            
            return "".join(response_parts)
            
        except Exception as e:
            logger.error("Streaming response generation failed", error=str(e))
            raise
    
    def _prepare_context(self, sources: List[DocumentSource]) -> str:
        """Prepare context string from document sources."""
        context_parts = []
        
        for i, source in enumerate(sources, 1):
            context_part = f"""
Document {i}: {source.title}
Content: {source.excerpt}
Relevance Score: {source.score:.3f}
---"""
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def _prepare_messages(self, query: str, context: str) -> List[BaseMessage]:
        """Prepare messages for LLM."""
        formatted_prompt = self.system_prompt.format(
            context=context,
            question=query
        )
        
        return [
            SystemMessage(content=formatted_prompt),
            HumanMessage(content=query)
        ]
    
    async def _handle_no_sources(self, query: str, start_time: float) -> QueryResponse:
        """Handle case when no relevant sources are found."""
        no_sources_response = (
            "I don't have enough information in my knowledge base to answer this question. "
            "The query didn't match any documents in the system. Please try rephrasing your "
            "question or ask about a different topic that might be covered in the available documents."
        )
        
        processing_time = time.time() - start_time
        
        return QueryResponse(
            response=no_sources_response,
            sources=[],
            query_id=f"query_{int(time.time())}",
            processing_time=processing_time
        )
    
    async def check_knowledge_boundary(self, query: str) -> Dict[str, Any]:
        """Check if query is within knowledge boundaries.
        
        Args:
            query: User query
            
        Returns:
            Dictionary with boundary check results
        """
        try:
            # Search for relevant documents with lower threshold
            sources = await self.vector_search.search_documents(
                query=query,
                max_results=3,
                score_threshold=0.5  # Lower threshold for boundary check
            )
            
            if not sources:
                return {
                    'within_boundary': False,
                    'confidence': 0.0,
                    'suggestion': 'Try asking about topics that might be covered in the knowledge base.'
                }
            
            # Calculate confidence based on best match score
            best_score = max(source.score for source in sources)
            avg_score = sum(source.score for source in sources) / len(sources)
            
            within_boundary = best_score > 0.7
            confidence = (best_score + avg_score) / 2
            
            suggestion = None
            if not within_boundary:
                if best_score > 0.5:
                    suggestion = "Your question is partially related to available information. Try being more specific."
                else:
                    suggestion = "This topic doesn't seem to be covered in the knowledge base."
            
            return {
                'within_boundary': within_boundary,
                'confidence': confidence,
                'best_match_score': best_score,
                'sources_found': len(sources),
                'suggestion': suggestion
            }
            
        except Exception as e:
            logger.error("Knowledge boundary check failed", error=str(e))
            return {
                'within_boundary': False,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def update_system_prompt(self, new_prompt: str):
        """Update the system prompt for RAG responses."""
        self.system_prompt = new_prompt
        logger.info("System prompt updated")
    
    def update_llm_config(self, model: str = None, temperature: float = None):
        """Update LLM configuration."""
        if model:
            self.llm.model_name = model
        if temperature is not None:
            self.llm.temperature = temperature
        
        logger.info("LLM configuration updated", 
                   model=model, 
                   temperature=temperature)

# Global RAG chain instance
rag_chain = RAGChain()