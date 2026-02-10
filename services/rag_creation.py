import os
from datetime import datetime
from uuid import uuid4
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_huggingface import HuggingFaceEmbeddings
from chunks import process_pdf

load_dotenv()

# Initialize Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME", "rag-index")
index = pc.Index(index_name)

# Set HuggingFace token in environment for HuggingFaceEmbeddings
os.environ["HF_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

# Initialize HuggingFace embeddings
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def upsert_documents(pdf_path: str):
    """Process PDF and upsert documents to Pinecone"""
    
    print(f"Processing PDF: {pdf_path}")
    documents = process_pdf(pdf_path)
    
    if not documents:
        print("No documents to process")
        return
    
    # Prepare vectors for Pinecone
    vectors = []
    
    for doc in documents:
        doc_id = doc["id"]
        page_content = doc["page_content"]
        metadata = doc["metadata"]
        
        # Generate embedding
        embedding = embeddings_model.embed_query(page_content)
        
        # Prepare vector with metadata
        vector = (
            doc_id,
            embedding,
            {
                "page_content": page_content,
                "page": metadata["page"],
                "chunk_index": metadata["chunk_index"],
                "chunk_id": metadata["chunk_id"],
                "source": metadata.get("source", pdf_path),
                "timestamp": datetime.now().isoformat()
            }
        )
        vectors.append(vector)
    
    # Upsert vectors to Pinecone in batches (max 100 vectors per request)
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        try:
            index.upsert(vectors=batch)
            print(f"✓ Upserted batch {i // batch_size + 1} ({len(batch)} vectors)")
        except Exception as e:
            print(f"✗ Error upserting batch: {e}")
    
    print(f"✓ Successfully processed and indexed {len(documents)} chunks")
    return len(documents)


if __name__ == "__main__":
    # Example usage - modify this path to your PDF location
    pdf_path = os.getenv("PDF_PATH", "documents/sample.pdf")
    
    if os.path.exists(pdf_path):
        upsert_documents(pdf_path)
    else:
        print(f"PDF file not found: {pdf_path}")
        print("Please set PDF_PATH environment variable or create the documents folder")

