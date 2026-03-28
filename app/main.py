import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.endpoints import router

from app.ingestion.indexer import DocumentIndexer
from app.retrieval.engine import RetrievalEngine
from app.retrieval.generator import AnswerGenerator
from app.core.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize components only once at startup
    logger.info("Starting up FastAPI application lifespan...")
    try:
        indexer = DocumentIndexer()
        indexer.load_or_create_index()
    except Exception as e:
        logger.warning(f"Failed to load or create index on startup: {e}")
        indexer = None

    # Safely store instances globally onto app.state
    if indexer and getattr(indexer, "index", None):
        engine = RetrievalEngine(indexer=indexer)
        generator = AnswerGenerator()
        
        app.state.indexer = indexer
        app.state.engine = engine
        app.state.generator = generator
        logger.info("RAG components (Indexer, Engine, Generator) successfully loaded into app.state.")
    else:
        app.state.indexer = None
        app.state.engine = None
        app.state.generator = None
        logger.warning("RAG system is severely degraded: running without an active index.")
        
    yield
    
    logger.info("Shutting down FastAPI application...")

# 1. Create FastAPI app instance
app = FastAPI(title="NASA Systems Engineering QA API", lifespan=lifespan)

# 3. Include API router
app.include_router(router)
