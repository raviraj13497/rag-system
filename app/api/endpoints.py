import logging
from fastapi import APIRouter, Request, HTTPException
from app.api.schemas import QueryRequest, QueryResponse, SourceCitation

logger = logging.getLogger(__name__)
router = APIRouter()

@router.get("/status")
def status(request: Request):
    """Healthcheck displaying offline indexer models binding matrix."""
    is_loaded = hasattr(request.app.state, "indexer") and request.app.state.indexer is not None and getattr(request.app.state.indexer, "index", None) is not None
    return {
        "status": "ok",
        "index_loaded": is_loaded
    }

@router.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest, request: Request):
    """Retrieval orchestrator cleanly mapping validated semantic queries to the multi-hop LLM."""
    q = payload.query.strip()
    if not q:
        logger.warning("API intercepted totally empty query string.")
        raise HTTPException(status_code=400, detail="Query strictly cannot be empty.")
        
    engine = getattr(request.app.state, "engine", None)
    generator = getattr(request.app.state, "generator", None)
    
    if not engine or not generator:
        logger.error("API forced to circumvent LLM routing: Indices strictly uninitialized.")
        raise HTTPException(status_code=503, detail="Index rigidly offline. Please run document offline indexing ingestion loops first.")
        
    logger.info(f"Incoming query processing started: '{q}'")
    
    try:
        import string
        
        lower_q = q.lower().strip()
        greetings = ["hi", "hello", "hey", "ok", "hey there"]
        
        if lower_q in greetings:
            return QueryResponse(
                answer="Hello! You can ask me questions about the NASA Systems Engineering Handbook.",
                relevance_score=1.0,
                sources=[]
            )
            
        # 0. Early guard for noise and invalid inputs natively mapping
        is_only_punct = all(char in string.punctuation or char.isspace() for char in q)
        words = [w for w in q.split() if any(c.isalnum() for c in w)]
        
        if is_only_punct or len(words) < 2:
            logger.warning(f"Query rejected securely pre-retrieval: Noise or <2 words. Query: '{q}'")
            return QueryResponse(
                answer="I didn’t understand that. Please ask a clear question about the handbook.",
                relevance_score=0.0,
                sources=[]
            )
            
        # 1. Pre-fetch native confidence purely formatting JSON metric accurately avoiding internal threshold shifts
        initial_results = engine.indexer.search(q, top_k=5)
        top_score = initial_results[0]["score"] if initial_results else 0.0

        # Reject semantically weak or irrelevant queries before LLM call
        if top_score < 0.3 and len(initial_results) < 2:
            logger.info(f"Rejected query due to low semantic relevance: {q}")
            return QueryResponse(
                answer="Insufficient context to answer this question",
                relevance_score=0.0,
                sources=[]
            )

        # 2. Main bounds testing
        has_context, nodes = engine.multi_hop_retrieve(q)
        
        # 3. Secure Fallback Routing 
        if not has_context:
            logger.warning("API terminating pipeline early securely natively inside pre-LLM strict boundaries.")
            return QueryResponse(
                answer="Insufficient context to answer this question",
                relevance_score=0.0,
                sources=[]
            )
            
        logger.info("API injecting safely formatted multi-hop context to isolated generation loop.")
        answer = generator.generate_answer(q, engine)
        
        # 4. Strict Deduplication and Merging formatting onto Pydantic 
        import re
        sources_map = {}
        for n in nodes:
            raw_sec = n.metadata.get("section_title") or n.metadata.get("chapter_title") or "Unknown Section"
            sec = re.sub(r'\.{2,}', '', raw_sec).strip()
            # Trim lingering TOC page enumeration noise
            sec = re.sub(r'\s+\d+$', '', sec).strip()
            # Formalize numeric headers
            if sec and sec[0].isdigit():
                sec = f"Section {sec}"
                
            sp = n.metadata.get("start_page")
            ep = n.metadata.get("end_page")
            
            if sec not in sources_map:
                sources_map[sec] = []
            if isinstance(sp, int): sources_map[sec].append(sp)
            elif str(sp).isdigit(): sources_map[sec].append(int(sp))
            if isinstance(ep, int): sources_map[sec].append(ep)
            elif str(ep).isdigit(): sources_map[sec].append(int(ep))
                    
        sources = []
        for k, v in list(sources_map.items())[:3]:
            if v:
                min_p, max_p = min(v), max(v)
                page_str = f"Pages {min_p}–{max_p}" if min_p != max_p else f"Page {min_p}"
            else:
                page_str = "Unknown"
            sources.append(SourceCitation(section=k, pages=page_str))
        
        logger.info("Response Status: 200 OK - Generating QueryResponse.")
        # This is FAISS similarity score, not a calibrated probability
        return QueryResponse(
            answer=answer,
            relevance_score=top_score,
            sources=sources
        )
            
    except Exception as e:
        logger.error(f"API runtime internal processing engine halted: {e}")
        raise HTTPException(status_code=500, detail="Internal unexpected orchestration processing error detected natively.")
