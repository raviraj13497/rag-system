import pytest
from app.ingestion.parser import PDFParser, DocumentChunk
from app.ingestion.chunker import TextChunker

def test_chapter_and_section_detection():
    parser = PDFParser()
    state = {"chapter": None, "section": None, "subsection": None}
    
    # Mocking standard PyMuPDF blocks tuples
    # Format: (x0, y0, x1, y1, text, block_no, block_type)
    mock_blocks = [
        (0, 0, 0, 0, "Chapter 4: System Design\n", 0, 0),
        (0, 0, 0, 0, "This is the intro to the chapter.\n", 1, 0),
        (0, 0, 0, 0, "4.1 Logical Architecture\n", 2, 0),
        (0, 0, 0, 0, "The logical architecture defines the system.\n", 3, 0),
        (0, 0, 0, 0, "4.1.2 Functional Allocation\n", 4, 0),
        (0, 0, 0, 0, "Functions are allocated to components.\n", 5, 0),
        (0, 0, 0, 0, "4.1.2.1 Deep Level Detail\n", 6, 0),
        (0, 0, 0, 0, "This is a Level 4 numbering test.\n", 7, 0),
    ]
    
    chunks = parser.parse_blocks(mock_blocks, page_num=10, current_state=state)
    
    assert len(chunks) == 4
    
    # Intro chunk
    assert chunks[0].text == "This is the intro to the chapter."
    assert chunks[0].chapter_title == "Chapter 4: System Design"
    assert chunks[0].section_title is None
    assert chunks[0].parent_section is None
    assert chunks[0].start_page == 10
    
    # Section 4.1 chunk
    assert chunks[1].text == "The logical architecture defines the system."
    assert chunks[1].section_title == "4.1 Logical Architecture"
    assert chunks[1].parent_section == "Chapter 4: System Design"
    
    # Section 4.1.2 chunk
    assert chunks[2].text == "Functions are allocated to components."
    assert chunks[2].subsection_title == "4.1.2 Functional Allocation"
    assert chunks[2].section_title == "4.1 Logical Architecture"
    assert chunks[2].parent_section == "4.1 Logical Architecture"
    
    # Level 4 numbering test chunk
    assert chunks[3].text == "This is a Level 4 numbering test."
    assert chunks[3].subsection_title == "4.1.2.1 Deep Level Detail"
    assert chunks[3].section_title == "4.1 Logical Architecture"
    assert chunks[3].parent_section == "4.1 Logical Architecture"

def test_regex_robustness():
    parser = PDFParser()
    state = {"chapter": None, "section": None, "subsection": None}
    
    # Test missing spaces and strange formatting
    mock_blocks = [
        (0, 0, 0, 0, "6.1Introduction\n", 0, 0),
        (0, 0, 0, 0, "Missing space works.\n", 1, 0),
        (0, 0, 0, 0, "6.1.2 - Subsection\n", 2, 0),
        (0, 0, 0, 0, "Hyphen works.\n", 3, 0)
    ]
    
    chunks = parser.parse_blocks(mock_blocks, page_num=1, current_state=state)
    assert len(chunks) == 2
    assert chunks[0].section_title == "6.1 Introduction"
    assert chunks[0].text == "Missing space works."
    assert chunks[1].subsection_title == "6.1.2 Subsection"
    assert chunks[1].text == "Hyphen works."
    assert chunks[1].parent_section == "6.1 Introduction"

def test_chunker_multi_page():
    chunker = TextChunker(max_chars=100)
    
    # We create two short chunks with same metadata but spanning page 1 and 2
    raw_chunks = [
        DocumentChunk("Paragraph page 1", start_page=1, end_page=1, section_title="4.1 Logic", parent_section="Ch 4"),
        DocumentChunk("Paragraph page 2", start_page=2, end_page=2, section_title="4.1 Logic", parent_section="Ch 4")
    ]
    
    final_chunks = chunker.chunk_documents(raw_chunks)
    assert len(final_chunks) == 1
    assert final_chunks[0].text == "Paragraph page 1 Paragraph page 2"
    assert final_chunks[0].start_page == 1
    assert final_chunks[0].end_page == 2
    assert final_chunks[0].parent_section == "Ch 4"

def test_no_headers():
    parser = PDFParser()
    state = {"chapter": "Chapter 1: Intro", "section": "1.1 Context", "subsection": None}
    
    mock_blocks = [
        (0, 0, 0, 0, "Normal paragraph text without any headers.\n", 0, 0)
    ]
    
    chunks = parser.parse_blocks(mock_blocks, page_num=5, current_state=state)
    
    assert len(chunks) == 1
    assert chunks[0].chapter_title == "Chapter 1: Intro"
    assert chunks[0].section_title == "1.1 Context"
    assert chunks[0].parent_section == "Chapter 1: Intro"

def test_empty_blocks_ignored():
    parser = PDFParser()
    state = {"chapter": "Chapter 1", "section": None, "subsection": None}
    
    mock_blocks = [
        (0, 0, 0, 0, "   \n", 0, 0),
        (0, 0, 0, 0, "Valid text.\n", 1, 0),
        (0, 0, 0, 0, "", 2, 0),
    ]
    
    chunks = parser.parse_blocks(mock_blocks, page_num=2, current_state=state)
    
    assert len(chunks) == 1
    assert chunks[0].text == "Valid text."
