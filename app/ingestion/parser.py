import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import fitz  # PyMuPDF

@dataclass
class DocumentChunk:
    text: str
    start_page: int
    end_page: int
    chapter_title: Optional[str] = None
    section_title: Optional[str] = None
    subsection_title: Optional[str] = None
    parent_section: Optional[str] = None

class PDFParser:
    def __init__(self):
        # Matches: "Chapter 4", "CHAPTER 2: System Architecture"
        self.chapter_pattern = re.compile(r"^(?:CHAPTER|Chapter)\s+(\d+)(?:\s*[:\-]?\s*(.*))?", re.IGNORECASE)
        # Matches numbers 4.1, 6.3.2, 6.3.2.1, 6.3.2.1.1 up to 4 levels, optionally followed by space/hyphen/colon and text.
        self.section_pattern = re.compile(r"^(\d+(?:\.\d+){1,4})[\s:\-]*(.+)$")

    def parse_blocks(self, blocks: List[Any], page_num: int, current_state: Dict[str, Optional[str]]) -> List[DocumentChunk]:
        """
        Processes standard PyMuPDF text blocks for a single page.
        Maintains parsing state in 'current_state' dict to carry over metadata across pages.
        """
        chunks = []
        for block in blocks:
            # PyMuPDF block tuple format: (x0, y0, x1, y1, text, block_no, block_type)
            if isinstance(block, tuple) and len(block) >= 5:
                # Text blocks have block_type == 0
                block_type = block[6] if len(block) >= 7 else 0
                if block_type != 0:
                    continue
                raw_text = block[4]
            elif isinstance(block, dict):
                raw_text = block.get("text", "")
            else:
                raw_text = str(block)

            # Basic cleanup of internal newlines
            text = raw_text.replace('\n', ' ').strip()
            # Collapse multiple spaces
            text = re.sub(r'\s+', ' ', text)

            if not text:
                continue
                
            # Filter Noisy / TOC Content
            if "..." in text or re.search(r'\.{3,}', text):
                continue
            if text.startswith("Figure "):
                continue
            # Drop mostly numbers / page index lines
            if len(text) > 0 and sum(1 for c in text if c.isdigit()) > len(text) / 2:
                continue

            # 1. Check if Chapter Header
            chapter_match = self.chapter_pattern.match(text)
            if chapter_match:
                chap_num = chapter_match.group(1)
                chap_title = chapter_match.group(2) or ""
                current_state["chapter"] = f"Chapter {chap_num}: {chap_title}".strip(": ")
                current_state["section"] = None
                current_state["subsection"] = None
                continue

            # 2. Check if Section/Subsection Header
            section_match = self.section_pattern.match(text)
            if section_match:
                numbering = section_match.group(1)
                title = section_match.group(2).strip()
                
                depth = len(numbering.split('.'))
                if depth == 2:
                    current_state["section"] = f"{numbering} {title}"
                    current_state["subsection"] = None
                elif depth >= 3:
                    current_state["subsection"] = f"{numbering} {title}"
                continue
                
            # Determine parent_section
            parent_section = None
            if current_state.get("subsection"):
                parent_section = current_state.get("section")
            elif current_state.get("section"):
                parent_section = current_state.get("chapter")
                
            # 3. Standard text paragraph bound to current state
            chunk = DocumentChunk(
                text=text,
                start_page=page_num,
                end_page=page_num,  # Paragraphs from parser assumed to fit on same page
                chapter_title=current_state.get("chapter"),
                section_title=current_state.get("section"),
                subsection_title=current_state.get("subsection"),
                parent_section=parent_section
            )
            
            # Require at least one layout metadata anchor
            if not chunk.chapter_title and not chunk.section_title:
                continue
                
            chunks.append(chunk)

        return chunks

    def parse_pdf(self, file_path: str) -> List[DocumentChunk]:
        """Ingest the entire PDF file and return contextualized raw paragraph chunks."""
        doc = fitz.open(file_path)
        all_chunks = []
        
        state = {
            "chapter": None,
            "section": None,
            "subsection": None
        }

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            blocks = page.get_text("blocks")
            # PyMuPDF indexes pages from 0, standard metadata is usually 1-indexed
            page_chunks = self.parse_blocks(blocks, page_idx + 1, state)
            all_chunks.extend(page_chunks)
            
        doc.close()
        return all_chunks
