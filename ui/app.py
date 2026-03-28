import streamlit as st
import requests

# Clean Decoupled API Boundaries
API_URL = "http://localhost:8000"
STATUS_ENDPOINT = f"{API_URL}/status"
QUERY_ENDPOINT = f"{API_URL}/query"
TIMEOUT_SECS = 45 # Buffer for OpenAI routing payloads natively avoiding hanging threads globally

st.set_page_config(page_title="Nebula", layout="centered")

st.markdown("""
<style>
    /* Subtle background styling and spacing for readability */
    .stChatMessage { border-radius: 10px; padding: 15px; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)

# Persistent state management securely avoiding routing overlays
if "messages" not in st.session_state:
    st.session_state.messages = []

def check_backend_status():
    """Securely polls the robust FastAPI healthcheck resolving index binding blocks locally."""
    try:
        response = requests.get(STATUS_ENDPOINT, timeout=3)
        if response.status_code == 200:
            data = response.json()
            return True, data.get("index_loaded", False)
        return False, False
    except requests.RequestException:
        return False, False

def query_backend(user_query: str):
    """Executes validated payloads across the isolated backend network gracefully handling routing timeouts."""
    try:
        response = requests.post(
            QUERY_ENDPOINT,
            json={"query": user_query},
            timeout=TIMEOUT_SECS
        )
        if response.status_code == 200:
            return response.json()
        elif response.status_code == 503:
            return {"error": "Index offline rigidly. Please ingest offline documents initially."}
        else:
            return {"error": f"API routing natively crashed: {response.text}"}
    except requests.Timeout:
        return {"error": "LLM inference request explicitly timed out."}
    except requests.ConnectionError:
        return {"error": "Failed binding socket to backend. Confirm Uvicorn is natively hosting port 8000."}
    except Exception as e:
        return {"error": f"Unexpected execution drift: {str(e)}"}

# --- Sidebar Topology ---
with st.sidebar:
    st.title("Nebula")
    st.markdown("**Systems Engineering Assistant**")
    st.markdown("Retrieval-Augmented Generation specifically bounded against the NASA Systems Engineering manual constraints.")
    
    st.divider()
    
    # Global Health Check indicator 
    st.subheader("Subsystem Health")
    is_online, index_loaded = check_backend_status()
    
    if is_online:
        if index_loaded:
            st.success("API Online & FAISS Index Active")
        else:
            st.warning("API Online (FAISS Index Missing)")
    else:
        st.error("Backend Interface Offline")

    if st.button("Clear Cache & Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Interaction Block ---
st.markdown("<h1 style='text-align: center;'>Nebula</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray;'>Reliable answers from the NASA Systems Engineering Handbook</p>", unsafe_allow_html=True)

# Render active session context natively securely
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "relevance_score" in msg and msg["role"] == "assistant" and msg.get("sources"):
            answer_text = msg.get("content", "")
            is_failure = (
                "Insufficient context" in answer_text or 
                "Answer generation is temporarily unavailable" in answer_text
            )
            if not is_failure:
                st.write("")
                st.markdown("**Sources:**")
                for s in msg["sources"]:
                    st.markdown(f"- {s['section']} ({s['pages']})")
                st.write("")
                # Scaled for readability — raw FAISS similarity score
                display_score = min(1.0, msg['relevance_score'] * 1.5)
                st.caption(f"Relevance Score: {display_score:.2f}")

# Prompt Inference Hook
if prompt := st.chat_input("Ask a question about NASA Systems Engineering..."):
    # Render user injection string locally
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Execute backend logic binding seamlessly over UI thread block natively
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = query_backend(prompt)
            
            if "error" in result:
                st.error(result["error"])
                st.session_state.messages.append({"role": "assistant", "content": result['error']})
            else:
                answer = result.get("answer", "Framework bypassed answer schema.")
                relevance_score = result.get("relevance_score", 0.0)
                sources = result.get("sources", [])
                
                # Reveal deeply analyzed output seamlessly 
                st.markdown(answer)
                
                is_failure = (
                    "Insufficient context" in answer or 
                    "Answer generation is temporarily unavailable" in answer
                )
                
                if sources and not is_failure:
                    st.write("")
                    st.markdown("**Sources:**")
                    for s in sources:
                        st.markdown(f"- {s['section']} ({s['pages']})")
                    st.write("")
                    # Scaled for readability — raw FAISS similarity score
                    display_score = min(1.0, relevance_score * 1.5)
                    st.caption(f"Relevance Score: {display_score:.2f}")
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "relevance_score": relevance_score,
                    "sources": sources
                })

# Append scrolling behavior for fluid chat iteration naturally
st.markdown(
    """
    <script>
        const chatContainer = window.parent.document.querySelector('section.main');
        if (chatContainer) {
            chatContainer.scrollTo({ top: chatContainer.scrollHeight, behavior: 'smooth' });
        }
    </script>
    """,
    unsafe_allow_html=True
)
