import os
import logging
from flask import Flask, request, jsonify
from rag_utils import load_faiss_index, retrieve, rag

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

rag_api = Flask("AuroraStayAPI")

# Instantiate Vector Store once at Startup
try:
    VECTORSTORE_PATH = os.path.join(os.path.dirname(__file__), "faiss_index") if "faiss_index" not in os.listdir('.') else "faiss_index"
    if not os.path.exists(VECTORSTORE_PATH) and os.path.exists("backend_files/faiss_index"):
        VECTORSTORE_PATH = "backend_files/faiss_index"
    vectorstore = load_faiss_index(VECTORSTORE_PATH)
except Exception as e:
    logger.error(f"Application failed to start due to loading vector store: {str(e)}")
    raise e

@rag_api.get("/")
def home():
    return "Welcome to the Aurora Stay RAG API!"

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    data = request.get_json(silent=True)
    if not data or "query" not in data:
        return jsonify({"error": "Missing required field 'query' in request payload"}), 400
        
    query = data["query"]
    k = data.get("k", 2)
    
    try:
        chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
        return jsonify({"query": query, "k": k, "relevant_chunks": chunks})
    except Exception as e:
        logger.error(f"Error retrieving relevant chunks: {str(e)}")
        return jsonify({"error": "An internal error occurred during retrieval"}), 500

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    data = request.get_json(silent=True)
    if not data or "query" not in data:
        return jsonify({"error": "Missing required field 'query' in request payload"}), 400
        
    query = data["query"]
    k = data.get("k", 2)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)
    
    try:
        answer, chunks = rag(
            query=query,
            k=k,
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            vectorstore=vectorstore
        )
        return jsonify({
            "query": query,
            "k": k,
            "model_name": model_name,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "relevant_chunks": chunks,
            "answer": answer
        })
    except Exception as e:
        logger.error(f"Error executing full RAG: {str(e)}")
        return jsonify({"error": f"An internal error occurred during execution: {str(e)}"}), 500

@rag_api.post("/v1/answer")
def answer():
    data = request.get_json(silent=True)
    if not data or "query" not in data:
        return jsonify({"error": "Missing required field 'query' in request payload"}), 400
        
    query = data["query"]
    k = data.get("k", 2)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)
    
    try:
        answer, _ = rag(
            query=query,
            k=k,
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            vectorstore=vectorstore
        )
        return jsonify({"answer": answer})
    except Exception as e:
        logger.error(f"Error executing answer extraction: {str(e)}")
        return jsonify({"error": "An internal error occurred during generation"}), 500

if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=7860, debug=True)
