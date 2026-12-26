
import os
import streamlit as st
from dotenv import load_dotenv

from agno.agent import Agent
from agno.models.groq import Groq
from agno.db.postgres import PostgresDb
from sqlalchemy import create_engine

# --------------------------------
# Configuration
# --------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(
    page_title="AI Assistant",
    page_icon="🤖",
    layout="wide"
)

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing. Add it to your .env file.")
    st.stop()

# --------------------------------
# Database configuration
# --------------------------------

os.makedirs("data", exist_ok=True)

DATABASE_URL = (
    st.secrets.get("DATABASE_URL")
    or os.getenv("DATABASE_URL")
)

db = PostgresDb(db_url=DATABASE_URL)

# --------------------------------
# Create AI Agent
# --------------------------------

@st.cache_resource
def create_agent():

    return Agent(
        name="Personal AI Assistant",

        model=Groq(
            id="openai/gpt-oss-20b",
            api_key=GROQ_API_KEY
        ),

        db=db,

        instructions=[
            "You are a helpful personal AI assistant.",
            "Answer questions about programming, technology, "
            "education, science, productivity and general knowledge.",
            "Remember useful information about the user.",
            "Use stored memories when they are relevant.",
            "Never invent personal information.",
            "If you do not know something, say so.",
            "Give clear and structured answers.",
            "Maintain conversation context."
        ],

        # Persistent memory
        update_memory_on_run=True,

        # Conversation history
        add_history_to_context=True,
        num_history_runs=5,

        markdown=True
    )


agent = create_agent()

# --------------------------------
# User and session configuration
# --------------------------------

# Demo ID: replace with authenticated user ID
USER_ID = "user_001"

if "session_id" not in st.session_state:
    st.session_state.session_id = "main_session"

if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------
# Sidebar
# --------------------------------

with st.sidebar:

    st.title("🤖 AI Assistant")

    st.caption("Powered by Agno + Groq")

    st.divider()

    st.subheader("Settings")

    st.write("Model: GPT OSS 20B")
    st.write("Memory: SQLite")
    st.write("User ID:", USER_ID)

    if st.button("➕ New Conversation", use_container_width=True):

        import uuid

        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []

        st.rerun()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown(
        """
        ### Features

        - Persistent memory
        - Chat history
        - User-specific memory
        - AI-powered responses
        """
    )

# --------------------------------
# Main interface
# --------------------------------

st.title("Personal AI Assistant")

st.caption(
    "Ask questions, learn new concepts and discuss your projects."
)

# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------
# Chat input
# --------------------------------

prompt = st.chat_input("Ask me anything...")

if prompt:

    # Save user message in Streamlit history
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                response = agent.run(
                    prompt,
                    user_id=USER_ID,
                    session_id=st.session_state.session_id
                )

                answer = response.content

                st.markdown(answer)

                # Save assistant response in UI history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(f"Error: {str(e)}")
