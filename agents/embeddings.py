import os
from dotenv import load_dotenv

load_dotenv()

# Pinecone initialization
try:
    from pinecone import Pinecone
    
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_api_key:
        raise ValueError("PINECONE_API_KEY environment variable is not set")
    
    pc = Pinecone(api_key=pinecone_api_key)
    index_name = os.getenv("PINECONE_INDEX_NAME", "rag-agent-384")
    index = pc.Index(index_name)
    print(f"✓ Connected to Pinecone index: {index_name}")
except Exception as e:
    print(f"⚠ Warning: Could not initialize Pinecone: {e}")
    index = None

# HuggingFace embeddings
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    
    # Set HuggingFace token in environment
    os.environ["HF_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
    
    embeddings_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    print("✓ HuggingFace embeddings model loaded")
except Exception as e:
    print(f"⚠ Warning: Could not initialize HuggingFace embeddings: {e}")
    embeddings_model = None


def get_embeddings(text):
    """Generate embeddings using HuggingFace"""
    try:
        if not embeddings_model:
            raise ValueError("Embeddings model not initialized")
        embedding = embeddings_model.embed_query(text)
        return embedding
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        raise


def get_similar_embeddings(text, limit=5):
    """Search for similar embeddings in Pinecone"""
    try:
        if not index:
            return ["No vector database connected. Please initialize Pinecone."]
        
        embedding = get_embeddings(text)
        
        # Query Pinecone for similar vectors
        results = index.query(
            vector=embedding,
            top_k=limit,
            include_metadata=True
        )
        
        # Extract the page content from metadata
        similar_docs = [
            match['metadata'].get('page_content', 'No content available') 
            for match in results['matches']
        ]
        return similar_docs if similar_docs else ["No relevant documents found"]
    
    except Exception as e:
        print(f"Error retrieving similar embeddings: {e}")
        return [f"Error in vector search: {str(e)}"]
