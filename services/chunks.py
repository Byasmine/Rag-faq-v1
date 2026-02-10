import os
from typing import List, Dict
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

# RecursiveCharacterTextSplitter splits long texts into smaller overlapping chunks.
# Arguments:
#   chunk_size: Maximum number of characters in each chunk
#   chunk_overlap: Number of characters that overlap between adjacent chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
)


def pdf_to_text(pdf_path: str) -> List[Dict]:
    """Extract text from PDF using LangChain PyPDFLoader"""
    try:
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        
        results = []
        for i, page in enumerate(pages, 1):
            results.append({
                "page": i,
                "text": page.page_content
            })
        
        print(f"✓ PDF loaded successfully with {len(pages)} pages")
        return results
    
    except FileNotFoundError:
        print(f"✗ PDF file not found: {pdf_path}")
        return []
    except Exception as e:
        print(f"✗ Error loading PDF: {e}")
        return []


def process_pdf(pdf_path: str) -> List[Dict]:
    """Process PDF and return chunked documents"""
    results = pdf_to_text(pdf_path)
    documents = []
    
    for result in results:
        page = result["page"]
        text = result["text"]
        chunks = splitter.split_text(text)
        
        for i, chunk in enumerate(chunks):
            doc_id = f"p-{page}-chunk-{i}"
            documents.append(
                {
                    "page_content": chunk,
                    "metadata": {
                        "page": page,
                        "chunk_index": i,
                        "chunk_id": doc_id,
                        "source": pdf_path
                    },
                    "id": doc_id,
                }
            )
    
    return documents
