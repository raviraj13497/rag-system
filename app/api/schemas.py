from pydantic import BaseModel, ConfigDict
from typing import List

class SourceCitation(BaseModel):
    section: str
    pages: str

class QueryRequest(BaseModel):
    query: str
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {"query": "How does automated docking work?"}
        }
    )

class QueryResponse(BaseModel):
    answer: str
    relevance_score: float
    sources: List[SourceCitation]
