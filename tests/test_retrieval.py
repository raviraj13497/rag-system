import pytest
from unittest.mock import MagicMock, patch
from llama_index.core.schema import TextNode

from app.retrieval.engine import RetrievalEngine
from app.retrieval.generator import AnswerGenerator

@pytest.fixture
def mock_indexer():
    indexer = MagicMock()
    
    # Mocking standard primary vector search node extraction logic
    good_node = TextNode(
        text="Docking consistently uses automated laser rangefinders.",
        metadata={"section_title": "4.1 Docking", "start_page": 22, "end_page": 22, "parent_section": "Chapter 4"}
    )
    
    # Mock parent sibling node designed for multi-hop expansion capture
    sibling_node = TextNode(
        text="Chapter 4 establishes the fundamental system design frameworks.",
        metadata={"section_title": "Chapter 4", "start_page": 20, "end_page": 21, "parent_section": None}
    )
    
    # Route response dynamically to test programmatic multi-hop
    def side_effect(search_query, top_k=5):
        if search_query == "Chapter 4":
            return [{"node": sibling_node, "score": 0.90}]
        return [{"node": good_node, "score": 0.85}] # High confidence match payload
        
    indexer.search.side_effect = side_effect
    return indexer

@pytest.fixture
def low_confidence_indexer():
    indexer = MagicMock()
    bad_node = TextNode(text="Irrelevant unrelated atmospheric parameters.")
    indexer.search.return_value = [{"node": bad_node, "score": 0.15}] # Dramatically below 0.5 strict score_threshold
    return indexer

def test_confidence_threshold_rejection(low_confidence_indexer):
    engine = RetrievalEngine(indexer=low_confidence_indexer, score_threshold=0.5)
    
    has_context, nodes = engine.multi_hop_retrieve("How does automated docking work?")
    
    assert not has_context
    assert len(nodes) == 0

def test_multi_hop_retrieval(mock_indexer):
    engine = RetrievalEngine(indexer=mock_indexer, score_threshold=0.5)
    
    has_context, nodes = engine.multi_hop_retrieve("How does automated docking work?", initial_top_k=1)
    
    assert has_context
    assert len(nodes) == 2  # Proves the initial node + the multi-hop parent/sibling node were successfully merged
    
    # Verify explicitly formatted structured constraints
    context_str = engine.format_context(nodes)
    assert "[Section: 4.1 Docking | Pages: 22]" in context_str
    assert "laser rangefinders." in context_str
    assert "[Section: Chapter 4 | Pages: 20-21]" in context_str

@patch("app.retrieval.generator.OpenAI")
def test_answer_generation_success(mock_openai, mock_indexer):
    # Bypass API payload logic directly via mocking framework
    mock_llm_instance = MagicMock()
    mock_llm_instance.complete.return_value = MagicMock(text="Docking uses laser rangefinders. (Section 4.1 Docking, Pages 22)")
    mock_openai.return_value = mock_llm_instance
    
    engine = RetrievalEngine(indexer=mock_indexer)
    generator = AnswerGenerator()
    
    answer = generator.generate_answer("How does automated docking work?", engine)
    
    assert "(Section 4.1 Docking, Pages 22)" in answer
    mock_llm_instance.complete.assert_called_once()

@patch("app.retrieval.generator.OpenAI")
def test_answer_generation_low_confidence_halting(mock_openai, low_confidence_indexer):
    # Verify secure LLM offloading behavior under strict failures evaluating score_threshold
    mock_llm_instance = MagicMock()
    mock_openai.return_value = mock_llm_instance
    
    engine = RetrievalEngine(indexer=low_confidence_indexer)
    generator = AnswerGenerator()
    
    answer = generator.generate_answer("How does automated docking work?", engine)
    
    assert answer == "Insufficient context to answer this question"
    # Essential assertion: LLM MUST NOT BE CALLED to prevent inference costs/damages on low scores
    mock_llm_instance.complete.assert_not_called()
