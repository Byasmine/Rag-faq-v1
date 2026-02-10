from .prompt import SYSTEM_PROMPT
from openai import OpenAI
import os
from dotenv import load_dotenv
from .embeddings import get_similar_embeddings

load_dotenv()

# Initialize GROQ client
groq_api_key = os.environ.get("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set")

client = OpenAI(
    api_key=groq_api_key,
    base_url="https://api.groq.com/openai/v1",
)
model = "openai/gpt-oss-20b"  # Use a valid GROQ model

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
]


def add_message(message, role="user"):
    """Add message to conversation history and retrieve relevant context"""
    try:
        messages.append({"role": role, "content": f"User question: {message}"})
        similar_embeddings = get_similar_embeddings(message, limit=3)
        
        context_str = '\n'.join(similar_embeddings) if similar_embeddings else "No relevant context found"
        messages.append(
            {
                "role": "assistant",
                "content": f"retrieved context: {context_str}",
            }
        )
        return messages
    except Exception as e:
        print(f"Error in add_message: {e}")
        raise


def conversation_agent(query):
    """Process user query and return AI response"""
    try:
        if not query or not str(query).strip():
            return "Please provide a query"
        
        add_message(query)
        response = client.chat.completions.create(
            model=model,
            messages=messages,
        )
        
        ai_response = response.choices[0].message.content
        add_message(ai_response, role="assistant")
        return ai_response
    
    except Exception as e:
        print(f"Error in conversation_agent: {e}")
        return f"Error processing your request: {str(e)}"
