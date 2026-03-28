from typing import List
from app.ingestion.parser import DocumentChunk

class TextChunker:
    def __init__(self, max_chars: int = 1500, overlap: int = 150):
        # Using characters as proxy for tokens to keep dependencies light, since chunking
        # strategies will evolve. Approx 4 characters per token -> ~350-400 tokens per chunk.
        self.max_chars = max_chars
        self.overlap = overlap

    def chunk_documents(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """
        Combines parsed paragraphs into robust semantic chunks while
        preserving document boundaries and metadata tags.
        """
        if not chunks:
            return []

        processed_chunks = []
        current_merged_text = []
        current_length = 0
        
        # Initialize context block
        current_meta = self._extract_meta(chunks[0])
        current_start_page = chunks[0].start_page
        current_end_page = chunks[0].end_page
        
        for chunk in chunks:
            meta = self._extract_meta(chunk)
            chunk_len = len(chunk.text)
            
            # Flush the current buffer if we hit a different metadata section,
            # or if adding this block violates the chunk size limit.
            if meta != current_meta or (current_length + chunk_len > self.max_chars and current_length > 0):
                if current_merged_text:
                    merged_text = " ".join(current_merged_text)
                    processed_chunks.append(self._create_chunk(merged_text, current_start_page, current_end_page, current_meta))
                
                # Start new buffer for this chunk
                current_merged_text = [chunk.text]
                current_length = chunk_len
                current_meta = meta
                
                # We record the page of the FIRST paragraph in this new chunk sequence
                current_start_page = chunk.start_page
                current_end_page = chunk.end_page
            else:
                current_merged_text.append(chunk.text)
                current_length += chunk_len
                
                # Broaden the end_page boundaries to encapsulate the new chunk paragraph
                current_end_page = max(current_end_page, chunk.end_page)
                
        # Flush whatever remains in the buffer
        if current_merged_text:
            merged_text = " ".join(current_merged_text)
            processed_chunks.append(self._create_chunk(merged_text, current_start_page, current_end_page, current_meta))
             
        return processed_chunks

    def _extract_meta(self, chunk: DocumentChunk) -> tuple:
        return (
            chunk.chapter_title, 
            chunk.section_title, 
            chunk.subsection_title, 
            chunk.parent_section
        )

    def _create_chunk(self, text: str, start_page: int, end_page: int, meta: tuple) -> DocumentChunk:
        return DocumentChunk(
            text=text,
            start_page=start_page,
            end_page=end_page,
            chapter_title=meta[0],
            section_title=meta[1],
            subsection_title=meta[2],
            parent_section=meta[3]
        )
