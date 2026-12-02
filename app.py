
import streamlit as st
import streamlit.components.v1 as components
import tempfile
import os
import hashlib
import json

from dotenv import load_dotenv
from google import genai

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder



# 1. PAGE CONFIGURATION


st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)



# 2. SESSION STATE

defaults = {
    "messages": [],
    "vector_store": None,
    "bm25_retriever": None,
    "pdf_hash": None,
    "pdf_name": None,
    "pdf_ready": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value



# 3. COLORS


PRIMARY = "#2563EB"
LIGHT = "#EFF6FF"
BUBBLE = "#DBEAFE"
HOVER = "#1D4ED8"



# 4. CUSTOM CSS


st.markdown("""
<style>

/* 
   MAIN APPLICATION
 */

.stApp {
    background: #FFFFFF;
    color: #1F2937;
}

.block-container {
    max-width: 1000px;
    padding-top: 1.5rem;
    padding-bottom: 7rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* 
   SIDEBAR
 */

section[data-testid="stSidebar"] {
    background: #F7F7F8;
    border-right: 1px solid #E5E7EB;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #172554;
}

/* 
   HEADINGS
 */

h1, h2, h3 {
    color: #172554 !important;
}

/* 
   CHAT MESSAGE COMMON
 */

[data-testid="stChatMessage"] {
    width: 100%;
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 12px;
    box-sizing: border-box;
}

/* 
   ASSISTANT MESSAGE - LEFT
 */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    flex-direction: row !important;
    justify-content: flex-start !important;
    text-align: left !important;
}

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) [data-testid="stChatMessageContent"] {
    text-align: left !important;
}

/* 
   USER MESSAGE - RIGHT
 */

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    background: #EFF6FF;
    border: 1px solid #DBEAFE;
    flex-direction: row-reverse !important;
    justify-content: flex-start !important;
    text-align: right !important;
}

[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) [data-testid="stChatMessageContent"] {
    text-align: right !important;
}

/* 
   CHAT INPUT
 */

[data-testid="stChatInput"] {
    width: 100%;
    border: 1px solid #D1D5DB;
    border-radius: 16px;
    background: #FFFFFF;
    box-sizing: border-box;
}

[data-testid="stChatInput"]:focus-within {
    border-color: #2563EB;
    box-shadow: 0 0 0 2px #EFF6FF;
}

/* 
   BUTTONS
 */

.stButton button {
    border-radius: 10px;
    border: 1px solid #E5E7EB;
    background: #FFFFFF;
    color: #475569;
    transition: all 0.2s ease;
}

.stButton button:hover {
    border-color: #2563EB;
    color: #2563EB;
    background: #EFF6FF;
}

/* Primary buttons */

.stButton button[kind="primary"] {
    background: #2563EB;
    color: white;
    border: none;
}

.stButton button[kind="primary"]:hover {
    background: #1D4ED8;
    color: white;
}

/* 
   CHAT ACTION BUTTONS
 */

.chat-actions [data-testid="stButton"] button {
    width: 40px !important;
    min-width: 40px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 !important;
    border-radius: 9px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 16px !important;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    color: #64748B;
    transition: all 0.2s ease;
}

.chat-actions [data-testid="stButton"] button:hover {
    background: #EFF6FF;
    border-color: #2563EB;
    color: #2563EB;
}

/* Copy iframe */

.chat-actions iframe {
    width: 40px !important;
    height: 38px !important;
    border: none !important;
}

/* 
   BRAND ICON
 */

.brand-icon button {
    width: 42px !important;
    height: 42px !important;
    min-height: 42px !important;
    padding: 0 !important;
    border-radius: 12px !important;
    font-size: 21px !important;
    background: #EFF6FF !important;
    border: 1px solid #DBEAFE !important;
    transition: all 0.2s ease;
}

.brand-icon button:hover {
    background: #DBEAFE !important;
    transform: scale(1.06);
}

/* 
   FILE UPLOADER
 */

[data-testid="stFileUploader"] {
    background: white;
    border-radius: 12px;
}

/* 
   EXPANDER
 */

[data-testid="stExpander"] {
    border: 1px solid #E5E7EB;
    border-radius: 10px;
}

/* 
   DIVIDER
 */

hr {
    border-color: #E5E7EB;
}

/* 
   CHAT INPUT WIDTH
 */

[data-testid="stBottom"] > div {
    max-width: 1000px;
}

</style>
""", unsafe_allow_html=True)



# 5. GEMINI CONFIGURATION


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.1-flash-lite"
)

if not API_KEY:
    st.error("GEMINI_API_KEY not found in .env")
    st.stop()

client = genai.Client(api_key=API_KEY)



# 6. EMBEDDING MODEL


@st.cache_resource
def load_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_reranker():
    """Load a lightweight Cross-Encoder once and reuse it across reruns."""
    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu"
    )



# 7. PDF PROCESSING



def process_pdf(pdf_bytes):

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(pdf_bytes)
            temp_path = temp_file.name

        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        if not documents:
            raise ValueError("No pages found in PDF.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No readable text found.")

        embeddings = load_embedding_model()

        # Semantic search using FAISS
        vector_store = FAISS.from_documents(
            chunks,
            embeddings
        )

        # Keyword search using BM25
        bm25_retriever = BM25Retriever.from_documents(
            chunks
        )

        bm25_retriever.k = 6

        return (
            vector_store,
            bm25_retriever,
            len(documents),
            len(chunks)
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# 8. RETRIEVE DOCUMENT CONTEXT


def retrieve_context(question):
    """Retrieve with FAISS + BM25, fuse rankings, then rerank with Cross-Encoder."""

    vector_store = st.session_state.vector_store
    bm25_retriever = st.session_state.bm25_retriever

    if vector_store is None or bm25_retriever is None:
        raise ValueError("Please upload and process a PDF before asking a question.")

    # 1. Semantic retrieval through FAISS
    faiss_results = vector_store.similarity_search(
        question,
        k=8
    )

    # 2. Keyword retrieval through BM25
    bm25_results = bm25_retriever.invoke(question)

    # 3. Reciprocal Rank Fusion (RRF) combines both ranked lists.
    # Page + content is used to avoid counting the same chunk twice.
    fused_scores = {}
    unique_documents = {}

    def add_ranked_results(results):
        for rank, doc in enumerate(results):
            key = (
                doc.metadata.get("page", "Unknown"),
                doc.page_content
            )
            unique_documents[key] = doc
            fused_scores[key] = fused_scores.get(key, 0.0) + (
                1.0 / (60 + rank + 1)
            )

    add_ranked_results(faiss_results)
    add_ranked_results(bm25_results)

    ranked_keys = sorted(
        fused_scores,
        key=lambda key: fused_scores[key],
        reverse=True
    )

    # Keep a candidate pool for the reranker.
    candidates = [
        unique_documents[key]
        for key in ranked_keys[:12]
    ]

    if not candidates:
        return "", []

    # 4. Cross-Encoder scores the question and each chunk together.
    reranker = load_reranker()
    question_document_pairs = [
        (question, doc.page_content)
        for doc in candidates
    ]
    relevance_scores = reranker.predict(question_document_pairs)

    # 5. Highest-scoring chunks are selected for Gemini.
    reranked_results = sorted(
        zip(candidates, relevance_scores),
        key=lambda item: float(item[1]),
        reverse=True
    )
    final_results = [
        doc for doc, score in reranked_results[:4]
    ]

    # 6. Build context and source-page details.
    context = "\n\n".join(
        doc.page_content for doc in final_results
    )

    sources = []
    for doc in final_results:
        page = doc.metadata.get("page", "Unknown")
        if isinstance(page, int):
            page += 1  # PyPDFLoader page metadata is zero-based.

        sources.append({
            "content": doc.page_content,
            "page": page
        })

    return context, sources



# 9. GEMINI RESPONSE


def generate_answer(question, context, history):

    history_text = ""

    for message in history[-10:]:

        role = (
            "User"
            if message["role"] == "user"
            else "Assistant"
        )

        history_text += (
            f"{role}: {message['content']}\n\n"
        )

    prompt = f"""
You are DocuMind AI, an intelligent PDF document
assistant.

YOUR OBJECTIVE:

Help users understand, analyze and explore their
uploaded PDF documents through natural conversation.

INSTRUCTIONS:

1. Carefully examine the retrieved PDF context.

2. For document-related questions, answer strictly
   using ONLY the information in the provided context.

3. If the answer to a document-related question is
   unavailable, respond exactly:

   "The answer is not available in the document."

4. For basic conceptual questions such as Python,
   Machine Learning, Database and Artificial Intelligence,
   provide simple and accurate general explanations.

5. Never invent document facts, statistics, figures
   or references.

6. Provide complete and detailed answers according
   to the user's question.

7. There is NO fixed word limit or line limit.

8. Explain concepts thoroughly whenever necessary.

9. Use headings, bullet points, numbered lists,
   tables and examples when useful.

10. Use conversation history to understand follow-up
    questions.

11. Avoid unnecessary repetition.

12. Maintain a professional and friendly tone.

CONVERSATION HISTORY:

{history_text}

RETRIEVED PDF CONTEXT:

{context}

CURRENT QUESTION:

{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text



# 10. COPY TO CLIPBOARD


def copy_button(text):

    safe_text = json.dumps(text)

    html = f"""
    <html>
    <body style="
        margin:0;
        padding:0;
        background:transparent;
        overflow:hidden;
    ">

        <button onclick="copyText()"
        style="
            width:40px;
            height:38px;
            padding:0;
            background:white;
            border:1px solid #E5E7EB;
            border-radius:9px;
            cursor:pointer;
            color:#64748B;
            font-size:16px;
            transition:all 0.2s ease;
        "
        title="Copy response">

            📋

        </button>

        <script>

        async function copyText() {{

            const text = {safe_text};

            try {{

                await navigator.clipboard.writeText(text);

                document.querySelector("button").innerText = "✓";

            }} catch(e) {{

                document.querySelector("button").innerText = "✕";

            }}

        }}

        </script>

    </body>
    </html>
    """

    components.html(
        html,
        height=38,
        width=40,
        scrolling=False
    )



# 11. SIDEBAR - PDF UPLOAD


with st.sidebar:

    st.markdown("# 📚 DocuMind AI")

    st.caption("Your intelligent PDF assistant")

    st.divider()

    st.markdown("### 📄 Upload PDF")

    uploaded_file = st.file_uploader(
        "Select your document",
        type=["pdf"],
        key="pdf_uploader"
    )

    if uploaded_file:

        pdf_bytes = uploaded_file.getvalue()

        current_hash = hashlib.md5(
            pdf_bytes
        ).hexdigest()

        if current_hash != st.session_state.pdf_hash:

            st.session_state.pdf_ready = False
            st.session_state.vector_store = None
            st.session_state.bm25_retriever = None
            st.session_state.messages = []

            with st.spinner("Analyzing document..."):

                try:

                    (
                    vector_store,
                    bm25_retriever,
                    pages,
                    chunks
                    ) = process_pdf(pdf_bytes)

                    st.session_state.vector_store = vector_store
                    st.session_state.bm25_retriever = bm25_retriever

                    st.session_state.pdf_hash = current_hash

                    st.session_state.pdf_name = uploaded_file.name

                    st.session_state.pdf_ready = True

                    st.session_state.messages = [
                        {
                            "role": "assistant",
                            "content": (
                                f"Hello! 👋 I've analyzed "
                                f"**{uploaded_file.name}**.\n\n"
                                "What would you like to know "
                                "about this document?"
                            ),
                            "sources": []
                        }
                    ]

                    st.rerun()

                except Exception as e:

                    st.error(f"Processing failed: {e}")

    if st.session_state.pdf_ready:

        st.divider()

        st.markdown("### 📋 Current Document")

        st.write(
            f"📄 {st.session_state.pdf_name}"
        )

        if st.button(
            "🗑️ Clear Chat",
            use_container_width=True
        ):

            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": (
                        "Your conversation has been cleared. "
                        "What would you like to know?"
                    ),
                    "sources": []
                }
            ]

            st.rerun()

        if st.button(
            "🔄 Remove PDF",
            use_container_width=True
        ):

            st.session_state.messages = []

            st.session_state.vector_store = None

            st.session_state.bm25_retriever = None

            st.session_state.pdf_hash = None

            st.session_state.pdf_name = None

            st.session_state.pdf_ready = False

            st.rerun()



# 12. MAIN HEADER






# with header_title:


st.markdown(
    """
    <h2 style="
        margin-top: 20px;
        margin-bottom: 5px;
        padding: 0;
        color: #172554;
    ">
        DocuMind AI
    </h2>
    """,
    unsafe_allow_html=True
)

st.caption(
    "Your intelligent document conversation assistant."
)



# 13. WELCOME SCREEN


if not st.session_state.pdf_ready:

    st.divider()

    left, center, right = st.columns([1, 2, 1])

    with center:

        with st.container(border=True):

            st.markdown(
                """
                <h1 style="
                    text-align:center;
                    font-size:55px;
                ">
                    📚
                </h1>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                "### Welcome to DocuMind AI"
            )

            st.write(
                "Upload your PDF and start chatting "
                "with your document."
            )

            st.info(
                "👈 Upload your PDF using the sidebar."
            )

            st.divider()

            st.write("📌 Ask questions about your document")

            st.write("📌 Get detailed explanations")

            st.write("📌 Summarize document content")

            st.write("📌 Ask follow-up questions")



# 14. CHAT INTERFACE


else:

    for index, message in enumerate(
        st.session_state.messages
    ):

        role = message["role"]

        with st.chat_message(role):

            st.markdown(message["content"])

            if role == "assistant":

                sources = message.get("sources", [])

                # PDF SOURCES

                if sources:

                    with st.expander(
                        "📄 View PDF Sources"
                    ):

                        for i, source in enumerate(sources):

                            st.markdown(
                                f"**Source {i + 1} — Page "
                                f"{source['page']}**"
                            )

                            st.write(source["content"])

                # INTERACTIVE CONTROLS

                if index == len(st.session_state.messages) - 1:

                    st.markdown(
                        '<div class="chat-actions">',
                        unsafe_allow_html=True
                    )

                    col1, col2, col3, col4 = st.columns(
                        [0.8, 0.8, 0.8, 8.05],
                        gap="small"
                    )

                    # COPY

                    with col1:

                        copy_button(message["content"])

                    # REGENERATE

                    with col2:

                        if st.button(
                            "🔄",
                            key=f"regenerate_{index}",
                            help="Regenerate response"
                        ):

                            if (
                                len(st.session_state.messages) >= 2
                                and st.session_state.messages[-2]["role"] == "user"
                            ):

                                question = (
                                    st.session_state.messages[-2]["content"]
                                )

                                history = (
                                    st.session_state.messages[:-2]
                                )

                                with st.spinner("Regenerating..."):

                                    context, sources = retrieve_context(
                                        question
                                    )

                                    answer = generate_answer(
                                        question,
                                        context,
                                        history
                                    )

                                    if answer:

                                        st.session_state.messages[-1] = {
                                            "role": "assistant",
                                            "content": answer,
                                            "sources": sources
                                        }

                                        st.rerun()

                    # LIKE

                    with col3:

                        if st.button(
                            "👍",
                            key=f"like_{index}",
                            help="Helpful response"
                        ):

                            st.toast(
                                "Thanks for your feedback!"
                            )

                    # DISLIKE

                    with col4:

                        if st.button(
                            "👎",
                            key=f"dislike_{index}",
                            help="Not helpful"
                        ):

                            st.toast(
                                "Thanks! Your feedback is noted."
                            )

                    st.markdown(
                        '</div>',
                        unsafe_allow_html=True
                    )


    
    # 15. CHAT INPUT
    

    user_question = st.chat_input(
        "Message DocuMind AI..."
    )

    
    # 16. HANDLE USER MESSAGE
    

    if user_question:

        # Save user question

        st.session_state.messages.append({
            "role": "user",
            "content": user_question
        })

        try:

            # Retrieve document context

            with st.spinner("Searching your document..."):

                context, sources = retrieve_context(
                    user_question
                )

            # Generate response

            with st.spinner("DocuMind AI is thinking..."):

                answer = generate_answer(
                    user_question,
                    context,
                    st.session_state.messages[:-1]
                    
                )

            if not answer:

                answer = (
                    "I could not generate a response. "
                    "Please try again."
                )

            # Save assistant response

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as e:

            st.session_state.messages.append({
                "role": "assistant",
                "content": f"An error occurred: {str(e)}",
                "sources": []
            })

        st.rerun()