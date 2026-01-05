from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
from api.documents import router as documents_router
from api.query import router as query_router
from api.websocket import router as websocket_router
from database.qdrant_client import vector_store
from utils.logger import configure_logging, get_logger
from config import settings

# Configure logging
configure_logging(settings.log_level)
logger = get_logger(__name__)

# Application lifespan management
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("RAG Web Service starting up...")
    
    # Initialize vector store connection
    try:
        await vector_store.connect()
        logger.info("Vector store connected successfully")
    except Exception as e:
        logger.error("Failed to connect to vector store", error=str(e))
        raise
    
    yield
    
    # Shutdown
    logger.info("RAG Web Service shutting down...")

# Create FastAPI application
app = FastAPI(
    title="RAG Web Service",
    description="Retrieval-Augmented Generation Web Service using LangChain and OpenAI",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(documents_router)
app.include_router(query_router)
app.include_router(websocket_router)

@app.get("/")
async def root():
    return {
        "message": "RAG Web Service API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
async def health_check():
    try:
        # Check vector store connection
        stats = await vector_store.get_collection_info()
        
        return {
            "status": "healthy",
            "services": {
                "vector_store": "connected",
                "api": "running"
            },
            "collection_stats": stats
        }
    except Exception as e:
        logger.error("Health check failed", error=str(e))
        return {
            "status": "unhealthy",
            "error": str(e),
            "services": {
                "vector_store": "disconnected",
                "api": "running"
            }
        }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)