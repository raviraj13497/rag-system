import os
import pytest
from unittest.mock import patch, MagicMock

from app.ingestion.parser import DocumentChunk
from app.ingestion.indexer import DocumentIndexer
from llama_index.core.schema import TextNode, NodeWithScore

@pytest.fixture
def dummy_chunks():
    return [
        DocumentChunk(
            text="Simulated spacecraft docking procedure.",
            start_page=42,
            end_page=43,
            chapter_title="Chapter 4: Ops",
            section_title="4.1 Docking",
            subsection_title=None,
            parent_section="Chapter 4: Ops"
        )
    ]

@pytest.fixture
def mock_embedding():
    # Mocking HuggingFaceEmbedding to bypass actual model payloads instantly
    with patch("app.ingestion.indexer.HuggingFaceEmbedding") as mock_hf:
        instance = mock_hf.return_value
        # Mock get_text_embedding to return a 384-dimensional vector dynamically for dimension extraction
        instance.get_text_embedding.return_value = [0.1] * 384
        yield mock_hf

def test_node_conversion(mock_embedding, dummy_chunks):
    indexer = DocumentIndexer()
    node = indexer._chunk_to_node(dummy_chunks[0])
    
    assert isinstance(node, TextNode)
    assert node.text == "Simulated spacecraft docking procedure."
    assert node.metadata["start_page"] == 42
    assert node.metadata["end_page"] == 43
    assert node.metadata["chapter_title"] == "Chapter 4: Ops"
    assert node.metadata["section_title"] == "4.1 Docking"
    assert node.metadata["subsection_title"] is None
    assert node.metadata["parent_section"] == "Chapter 4: Ops"

@patch("app.ingestion.indexer.os.path.exists")
@patch("app.ingestion.indexer.os.listdir")
@patch("app.ingestion.indexer.os.makedirs")
@patch("app.ingestion.indexer.VectorStoreIndex")
@patch("app.ingestion.indexer.StorageContext")
@patch("app.ingestion.indexer.FaissVectorStore")
@patch("app.ingestion.indexer.faiss.IndexFlatL2")
def test_create_new_index(
    mock_faiss_l2, mock_faiss_store, mock_storage, mock_vsi, mock_makedirs, mock_listdir, mock_exists, mock_embedding, dummy_chunks
):
    mock_exists.return_value = False
    
    indexer = DocumentIndexer(storage_dir="./mock_dir")
    # Verify dynamic embedding dimension logic extracted 384 from mock
    assert indexer.vector_dim == 384
    
    indexer.load_or_create_index(dummy_chunks)
    
    mock_faiss_l2.assert_called_once_with(384)
    # Validate StorageContext was initialized exactly from defaults with kwargs
    mock_storage.from_defaults.assert_called_once()
    mock_vsi.assert_called_once()
    
    vsi_instance = mock_vsi.return_value
    vsi_instance.storage_context.persist.assert_called_once_with(persist_dir="./mock_dir")

@patch("app.ingestion.indexer.os.path.exists")
@patch("app.ingestion.indexer.os.listdir")
@patch("app.ingestion.indexer.load_index_from_storage")
@patch("app.ingestion.indexer.StorageContext")
@patch("app.ingestion.indexer.FaissVectorStore")
def test_load_existing_index(
    mock_faiss_store, mock_storage, mock_load, mock_listdir, mock_exists, mock_embedding
):
    mock_exists.return_value = True
    mock_listdir.return_value = ["default__vector_store.json"]
    
    indexer = DocumentIndexer(storage_dir="./mock_dir")
    indexer.load_or_create_index()
    
    mock_faiss_store.from_persist_dir.assert_called_once_with("./mock_dir")
    mock_storage.from_defaults.assert_called_once()
    mock_load.assert_called_once()

def test_search_results_scores(mock_embedding):
    indexer = DocumentIndexer()
    
    # Mock the index and retriever behavioral flows
    mock_index = MagicMock()
    mock_retriever = MagicMock()
    
    # Create fake returned nodes with scores properly attached
    fake_node = TextNode(text="Fake retrieved node text")
    mock_retriever.retrieve.return_value = [
        NodeWithScore(node=fake_node, score=0.85)
    ]
    mock_index.as_retriever.return_value = mock_retriever
    
    indexer.index = mock_index
    
    results = indexer.search("test query", top_k=1)
    
    assert len(results) == 1
    assert "node" in results[0]
    assert "score" in results[0]
    assert results[0]["node"].text == "Fake retrieved node text"
    assert results[0]["score"] == 0.85
