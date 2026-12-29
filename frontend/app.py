import os
import streamlit as st
import requests

# Configuration
DEFAULT_BACKEND_URL = "http://localhost:7860"
BACKEND_URL = os.getenv("BACKEND_URL", DEFAULT_BACKEND_URL).rstrip("/")

# Page configuration
st.set_page_config(
    page_title="AuroraStay - Policy QnA",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional Visual Styling for Hotel Staff
st.markdown("""
    <style>
        .main {
            background-color: #fcfcfd;
        }
        .stButton>button {
            background-color: #1A365D !important;
            color: white !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
            border: none !important;
            padding: 0.5rem 1.5rem !important;
        }
        .stButton>button:hover {
            background-color: #2A4365 !important;
        }
        .sidebar-header {
            color: #1A365D;
            font-weight: bold;
            font-size: 1.25rem;
            border-bottom: 2px solid #E2E8F0;
            padding-bottom: 0.5rem;
            margin-bottom: 1rem;
        }
        .answer-box {
            background-color: #F7FAFC;
            border-left: 4px solid #3182CE;
            padding: 1.5rem;
            border-radius: 4px;
            margin-top: 1rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
    </style>
""", unsafe_allow_html=True)

# App Header
st.markdown("# 🏨 AuroraStay QnA Portal")
st.markdown("""
Welcome to the internal policy assistant. This tool allows front-desk and support teams to search across the group's room, booking, conduct, and refund guidelines to provide accurate, grounded information for guests.
""")

# Sidebar - Parameter Configuration
with st.sidebar:
    st.markdown('<div class="sidebar-header">⚙️ Control Parameters</div>', unsafe_allow_html=True)
    
    k = st.slider(
        "Context Chunks (k)",
        min_value=1,
        max_value=10,
        value=4,
        help="Number of relevant policy document chunks to retrieve."
    )
    
    temperature = st.slider(
        "LLM Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
        help="Lower values ensure highly consistent and exact responses."
    )
    
    max_tokens = st.slider(
        "Max Tokens Limit",
        min_value=64,
        max_value=1024,
        value=512,
        step=64,
        help="The length ceiling for the synthesized response."
    )
    
    st.markdown("---")
    st.info(f"**Target Backend:** `{BACKEND_URL}`")

# Main Panel
col1, col2 = st.columns([3, 1])

with col1:
    query = st.text_input(
        "Enter Guest Query or Policy Question:",
        placeholder="e.g., What are the pet fees and rules at ASH-MIA Brickell?",
    )

with col2:
    response_mode = st.radio(
        "Output Presentation:",
        options=["Answer only", "Answer + Relevant Chunks"],
        index=1
    )

if st.button("Fetch Answer", type="primary"):
    if not query.strip():
        st.warning("⚠️ Please enter a question before submitting.")
    else:
        # Route dynamically to backend
        endpoint = "/v1/answer" if response_mode == "Answer only" else "/v1/answer_with_relevant_chunks"
        url = f"{BACKEND_URL}{endpoint}"
        
        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            with st.spinner("Retrieving documents and generating response..."):
                response = requests.post(url, json=payload, timeout=45)
                
            if response.status_code == 200:
                data = response.json()
                
                st.markdown("### 💬 Synthesized Answer")
                st.markdown(f'<div class="answer-box">{data["answer"]}</div>', unsafe_allow_html=True)
                
                if response_mode == "Answer + Relevant Chunks" and "relevant_chunks" in data:
                    st.markdown("### 📑 Supporting Policy Source Chunks")
                    for idx, chunk in enumerate(data["relevant_chunks"], start=1):
                        with st.expander(f"Source Reference {idx}"):
                            st.text_area("Chunk Content", value=chunk, height=180, disabled=True)
            else:
                st.error(f"❌ Server returned an error (HTTP {response.status_code}). Detail: {response.text}")
                
        except requests.exceptions.Timeout:
            st.error("⏰ The connection timed out. Please check your backend load.")
        except requests.exceptions.ConnectionError:
            st.error("🔌 Connection error. Please verify that your backend Flask API is active and reachable.")
        except Exception as e:
            st.error(f"⚠️ An unexpected error occurred: {str(e)}")
