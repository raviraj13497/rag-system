import os
import faiss
import logging
from typing import List, Optional, Dict, Any
from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.core.schema import TextNode
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from app.ingestion.parser import DocumentChunk

logger = logging.getLogger(__name__)

class DocumentIndexer:
    def __init__(self, storage_dir: str = "./storage/faiss_index", model_name: str = "BAAI/bge-small-en-v1.5"):
        self.storage_dir = storage_dir
        self.embed_model = HuggingFaceEmbedding(model_name=model_name)
        
        # Dynamically determine the embedding dimension to decouple system from specific model structures
        sample_embedding = self.embed_model.get_text_embedding("sample")
        self.vector_dim = len(sample_embedding)
        
        self.index: Optional[VectorStoreIndex] = None

    def _chunk_to_node(self, chunk: DocumentChunk) -> TextNode:
        """Converts a parsed document chunk into a TextNode, explicitly keeping None for missing metadata."""
        return TextNode(
            text=chunk.text,
            metadata={
                "start_page": chunk.start_page,
                "end_page": chunk.end_page,
                "chapter_title": chunk.chapter_title,
                "section_title": chunk.section_title,
                "subsection_title": chunk.subsection_title,
                "parent_section": chunk.parent_section,
            }
        )

    def _create_new_index(self, nodes: List[TextNode]) -> VectorStoreIndex:
        """Initializes a new FAISS vector space, embeds texts, and saves persistently to disk."""
        faiss_index = faiss.IndexFlatL2(self.vector_dim)
        vector_store = FaissVectorStore(faiss_index=faiss_index)
        
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        self.index = VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            embed_model=self.embed_model
        )
        
        os.makedirs(self.storage_dir, exist_ok=True)
        self.index.storage_context.persist(persist_dir=self.storage_dir)
        return self.index

    def _load_existing_index(self) -> VectorStoreIndex:
        """Loads vector layouts from previously persisted offline index."""
        vector_store = FaissVectorStore.from_persist_dir(self.storage_dir)
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store, persist_dir=self.storage_dir
        )
        self.index = load_index_from_storage(
            storage_context=storage_context,
            embed_model=self.embed_model
        )
        return self.index

    def load_or_create_index(self, chunks: Optional[List[DocumentChunk]] = None) -> VectorStoreIndex:
        """On startup check for index, if exists -> load, else -> create."""
        if os.path.exists(self.storage_dir) and os.listdir(self.storage_dir):
            try:
                logger.info(f"Loading existing FAISS index from {self.storage_dir}...")
                return self._load_existing_index()
            except Exception as e:
                logger.warning(f"Failed to load existing index: {e}. Falling back to creation.")
        
        if not chunks:
            raise ValueError("No existing index found, and no chunks provided to create one.")
            
        logger.info("Creating new FAISS index from documents...")
        nodes = [self._chunk_to_node(chunk) for chunk in chunks]
        return self._create_new_index(nodes)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Basic Retrieval Interface: returns matching top_k similar nodes along with similarity scores."""
        if not self.index:
            raise ValueError("FAISS Index is not loaded. Call load_or_create_index() first.")
            
        retriever = self.index.as_retriever(similarity_top_k=top_k)
        retrieved_nodes = retriever.retrieve(query)
        
        return [
            {
                "node": scored_node.node,
                "score": scored_node.score
            }
            for scored_node in retrieved_nodes
        ]
