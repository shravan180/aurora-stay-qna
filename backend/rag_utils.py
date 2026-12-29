import os
import logging
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy model & vector store initialization helper for modular re-use
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="HarishMaths/Hotel-Policy-Embedding",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

def load_faiss_index(path="faiss_index"):
    try:
        embeddings = get_embeddings()
        vectorstore = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
        logger.info(f"Successfully loaded FAISS index with {vectorstore.index.ntotal} vectors from {path}")
        return vectorstore
    except Exception as e:
        logger.error(f"Error loading FAISS index: {str(e)}")
        raise e

def retrieve(query: str, k: int = 2, vectorstore=None) -> list:
    if not query or not query.strip():
        return []
    if vectorstore is None:
        raise ValueError("Vectorstore must be provided for retrieval.")
    results = vectorstore.similarity_search(query, k=k)
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

def generate(query: str, retrieved_chunks: list, model: ChatOpenAI) -> str:
    rules = """
    1. Use ONLY information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Never invent hotel policies, prices, deadlines, benefits, or exceptions. Present only verified facts.
    4. Distinguish clearly between confirmed information and missing or unverified information.
    5. Identify and report conflicting policy information if found in the retrieved context instead of silently choosing one.
    6. If the retrieved context is insufficient to answer the query completely, state exactly:
       "The available policy documents do not contain enough information to answer this question."
    7. Answer the user's specific question directly and ensure the response is concise, professional, and suitable for hotel staff.
    """
    
    prompt = f"""
    You are an AI assistant answering questions about AuroraStay Hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """
    return model.invoke(prompt).content

def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not configured.")
        
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=api_key,
        openai_api_base=api_base
    )
    
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    answer = generate(query=query, retrieved_chunks=retrieved_chunks, model=model)
    return answer, retrieved_chunks
