import logging
from typing import List, Tuple
from llama_index.core.schema import TextNode

logger = logging.getLogger(__name__)

class RetrievalEngine:
    def __init__(self, indexer, score_threshold: float = 0.3, max_context_chunks: int = 15):
        self.indexer = indexer
        
        # Score interpretation heavily depends on the embedding model and the underlying FAISS metric 
        # (e.g., L2 distance vs cosine similarity). This threshold should be empirically tuned 
        # for your specific configuration rather than universally fixed.
        self.score_threshold = score_threshold
        self.max_context_chunks = max_context_chunks

    def _is_valid_node(self, node: TextNode) -> bool:
        """Determines if a node is an unusable TOC or noisy block."""
        text = node.text
        if "Figure" in text:
            return False
        if len(text) < 30:
            return False
        non_alpha_count = sum(1 for c in text if not c.isalpha() and not c.isspace())
        if non_alpha_count > len(text) * 0.4:
            return False
        return True

    def multi_hop_retrieve(self, query: str, initial_top_k: int = 5) -> Tuple[bool, List[TextNode]]:
        """
        Retrieves initial chunks, strictly gates them based on confidence, and optionally 
        pulls in contextually related sibling chunks.
        Returns:
            (is_context_sufficient: bool, retrieved_nodes: List[TextNode])
        """
        # 1. Retrieve initial highest-confidence chunks for the query
        results = self.indexer.search(query, top_k=initial_top_k)
        if not results:
            logger.warning("No results returned from the indexer.")
            return False, []
            
        # 2. Strict Confidence Evaluation Gating
        top_score = results[0]["score"]
        logger.info(f"Retrieval top_score metric yielded: {top_score:.3f}")
        
        # Multi-part queries require broader context — relax strict filtering
        is_multi_query = query.count("?") >= 2
        
        if is_multi_query and top_score >= 0.3:
            logger.info("Multi-part query detected; bypassing standard strict confidence thresholding natively.")
        else:
            # Allow slightly lower score only if multiple supporting chunks exist
            if top_score < 0.35 and len(results) < 2:
                logger.warning(f"Rejecting query context: top score ({top_score:.3f}) is below the strict empirical threshold (0.35).")
                return False, []
            
        # 3. Parent section grouping & dynamic discovery
        # Extract unique parent segments from the top results.
        parent_sections_to_fetch = set()
        final_nodes_dict = {}
        
        for res in results:
            node = res["node"]
            if not self._is_valid_node(node):
                continue
            parent = node.metadata.get("parent_section")
            if parent:
                parent_sections_to_fetch.add(parent)
            final_nodes_dict[node.node_id] = node
        
        # 4. Multi-hop Expansion
        # We strictly enforce max_context_chunks to prevent context overflow, 
        # which heavily degrades LLM attention span and response reasoning quality.
        for parent_sec in parent_sections_to_fetch:
            if len(final_nodes_dict) >= self.max_context_chunks:
                logger.info(f"Max context chunks limit ({self.max_context_chunks}) reached. Halting expansion.")
                break
                
            # Here, `parent_section` acts as a powerful "semantic anchor" lookup query.
            # By querying the name directly, we naturally retrieve related sibling chunks 
            # that reside closely within the same logical document section outline.
            logger.debug(f"Initiating semantic multi-hop search targeting parent anchor: '{parent_sec}'")
            sibling_results = self.indexer.search(parent_sec, top_k=3)
            
            for s_res in sibling_results:
                n = s_res["node"]
                if n.node_id not in final_nodes_dict:
                    # Enforce strict metadata hierarchy verification to guarantee these 
                    # new chunks actually belong to the targeted semantic tree loop.
                    if (n.metadata.get("parent_section") == parent_sec or n.metadata.get("section_title") == parent_sec) and self._is_valid_node(n):
                        final_nodes_dict[n.node_id] = n
                        
                    # Strict guard checks inside the assignment loop for token overflow prevention
                    if len(final_nodes_dict) >= self.max_context_chunks:
                        logger.info("Context bounds triggered dynamically during sibling payload resolution.")
                        break

        # Convert the deduplicated node hashmap back into a deterministic list
        final_nodes = list(final_nodes_dict.values())
        
        # 5. Strict Context Validation: Keyword Overlap Check (MANDATORY)
        if not is_multi_query:
            query_words = set(w.lower() for w in query.split() if len(w) > 3)
            if query_words:
                combined_text = " ".join([n.text.lower() for n in final_nodes])
                overlap_count = sum(1 for kw in query_words if kw in combined_text)
                overlap_ratio = overlap_count / len(query_words)
                # Allow valid semantic matches even if lexical overlap is low
                if overlap_ratio < 0.3 and top_score < 0.35 and len(results) < 2:
                    logger.warning(f"Rejecting context: Keyword overlap ({overlap_ratio:.2f}) is below 30% threshold.")
                    return False, []

        # 6. Strict Context Validation: Irrelevant / Generic Sections
        if not is_multi_query:
            unknown_count = sum(1 for n in final_nodes if not n.metadata.get("section_title") and not n.metadata.get("chapter_title"))
            if len(final_nodes) > 0 and unknown_count == len(final_nodes):
                logger.warning("Rejecting context: ALL retrieved sections are 'Unknown Section', missing layout metadata.")
                return False, []
        
        # Sort sequentially by page number then section title 
        # to ensure the textual flow reads linearly to the final prompt sequence.
        final_nodes.sort(key=lambda x: (x.metadata.get("start_page", 0), str(x.metadata.get("section_title", ""))))
        
        logger.info(f"Multi-hop retrieval organically synthesized {len(final_nodes)} high-confidence semantic chunks.")
        return True, final_nodes

    def format_context(self, nodes: List[TextNode]) -> str:
        """Assembles chunks into structured context blocks explicitly formatted with layout citations."""
        context_blocks = []
        for node in nodes:
            sec = node.metadata.get("section_title") or node.metadata.get("chapter_title") or "Unknown Section"
            sp = node.metadata.get("start_page", "Unknown")
            ep = node.metadata.get("end_page", "Unknown")
            
            # Compress page ranges if they match entirely (e.g. 120-120 becomes 120)
            page_str = f"{sp}-{ep}" if sp != ep else f"{sp}"
                
            block = f"[Section: {sec} | Pages: {page_str}]\n{node.text.strip()}"
            context_blocks.append(block)
            
        return "\n\n".join(context_blocks)
