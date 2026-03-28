import sys
import os
import argparse
import logging

# Add project root to sys.path so we can import 'app'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ingestion.parser import PDFParser
from app.ingestion.chunker import TextChunker
from app.ingestion.indexer import DocumentIndexer
from app.core.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Ingest a PDF document into the FAISS index.")
    parser.add_argument("pdf_path", type=str, help="Path to the PDF file to ingest.")
    args = parser.parse_args()

    if not os.path.exists(args.pdf_path):
        logger.error(f"File not found: {args.pdf_path}")
        sys.exit(1)

    logger.info(f"Starting ingestion of {args.pdf_path}")
    
    # 1. Parse PDF
    pdf_parser = PDFParser()
    logger.info("Parsing PDF...")
    raw_chunks = pdf_parser.parse_pdf(args.pdf_path)
    logger.info(f"Extracted {len(raw_chunks)} raw paragraphs from PDF.")

    # 2. Chunk Documents
    chunker = TextChunker()
    logger.info("Chunking text...")
    processed_chunks = chunker.chunk_documents(raw_chunks)
    logger.info(f"Generated {len(processed_chunks)} combined semantic chunks.")

    # 3. Create Index
    indexer = DocumentIndexer()
    logger.info("Creating FAISS index...")
    # This will create a new index if it doesn't exist, falling back to creating one with the chunks provided
    indexer.load_or_create_index(processed_chunks)
    logger.info("Ingestion complete. The FAISS index has been built and saved.")

if __name__ == "__main__":
    main()
