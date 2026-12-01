# 📚 DocuMind AI – Intelligent PDF Chatbot using RAG

**DocuMind AI** is an AI-powered PDF conversational assistant that allows users to upload PDF documents and interact with their content using natural language.

The application uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from uploaded documents and generate context-aware responses using Google's Gemini API.

Users can ask questions, explore document content, get detailed explanations, and ask follow-up questions through an interactive ChatGPT-style interface.

---

## 🚀 Key Features

- **PDF Upload:** Upload and process PDF documents directly through the application.
- **Intelligent Document Processing:** Extract text from PDF pages and divide it into smaller chunks.
- **Text Embeddings:** Convert document chunks into numerical vector representations using Hugging Face embeddings.
- **Semantic Search:** Retrieve relevant document information using FAISS vector search.
- **AI-Powered Responses:** Generate contextual answers using Google's Gemini API.
- **Conversational Chat:** Ask follow-up questions while maintaining conversation history.
- **Source References:** View retrieved PDF content along with its original page numbers.
- **Response Regeneration:** Generate an alternative response to a question.
- **Copy Responses:** Copy AI-generated answers using the clipboard.
- **Feedback System:** Like or dislike AI responses.
- **Interactive UI:** Clean, responsive Streamlit chat interface.
- **PDF Management:** Clear conversations or remove the uploaded document.

---

## 🧠 Project Architecture

DocuMind AI follows a Retrieval-Augmented Generation (RAG) architecture.

```text
              USER
                |
                v
        STREAMLIT CHAT UI
                |
                v
           PDF UPLOAD
                |
                v
        PDF TEXT EXTRACTION
           (PyPDFLoader)
                |
                v
        TEXT CHUNKING
   (RecursiveCharacterTextSplitter)
                |
                v
       TEXT EMBEDDINGS
  (HuggingFace MiniLM Model)
                |
                v
         FAISS VECTOR STORE
                |
                |
       USER ASKS A QUESTION
                |
                v
       QUESTION EMBEDDING
                |
                v
        SEMANTIC RETRIEVAL
                |
                v
       RELEVANT DOCUMENT
             CONTEXT
                |
                v
         GEMINI LLM API
                |
                v
       CONTEXTUAL RESPONSE
                |
                v
        DISPLAY IN CHAT UI
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Google Gemini API | AI response generation |
| LangChain | Document processing and RAG integration |
| PyPDFLoader | PDF text extraction |
| Hugging Face | Text embedding generation |
| Sentence Transformers | Semantic text embeddings |
| FAISS | Vector storage and similarity search |
| RecursiveCharacterTextSplitter | Document chunking |
| HTML, CSS, JavaScript | UI customization and clipboard functionality |
| python-dotenv | Environment variable management |

---

## 📂 Project Structure

```text
DocuMind-AI/
│
├── app.py
│
├── .env
├── .gitignore
├── requirements.txt
│
└── README.md
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/48Shruti/DocuMind-AI.git
```

### 2. Navigate to the Project Folder

```bash
cd DocuMind-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
venv\Scripts\activate.bat
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Gemini API

Create a `.env` file in the root directory.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.1-flash-lite
```

Get your Gemini API key from:

https://aistudio.google.com/apikey

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

Default local address:

```text
http://localhost:8501
```

---

## 📦 Requirements

Add the following dependencies to your `requirements.txt`:

```text
streamlit
python-dotenv
google-genai
langchain-community
langchain-text-splitters
langchain-huggingface
faiss-cpu
sentence-transformers
pypdf
```

---

## 🔍 How It Works

### Step 1: Upload a PDF

Users upload a PDF document through the Streamlit sidebar.

### Step 2: Extract Document Text

PyPDFLoader extracts text from each page of the uploaded PDF.

### Step 3: Split Text into Chunks

The extracted text is divided into smaller chunks using RecursiveCharacterTextSplitter.

**Current configuration:**

- Chunk Size: 500 characters
- Chunk Overlap: 100 characters

### Step 4: Generate Embeddings

The Hugging Face model:

`sentence-transformers/all-MiniLM-L6-v2`

converts document chunks into vector embeddings.

### Step 5: Store Embeddings in FAISS

FAISS creates an efficient vector index for similarity-based document retrieval.

### Step 6: Retrieve Relevant Context

When a user asks a question, the application retrieves the four most relevant document chunks.

### Step 7: Generate AI Responses

The retrieved context and conversation history are passed to the Gemini API.

Gemini generates a natural-language response based on the supplied information.

### Step 8: Display the Answer

The generated answer appears in the chat interface along with relevant PDF source references.

---

## 💬 Example Use Cases

- Ask questions about academic notes and study materials.
- Understand technical documentation.
- Summarize research papers.
- Extract important information from reports.
- Explore business and financial documents.
- Ask questions about educational PDFs.
- Understand lengthy documentation through conversational interaction.

---

## 🔐 Environment Variables and Security

Never upload your Gemini API key to GitHub.

Add the following to your `.gitignore` file:

```gitignore
.env
venv/
__pycache__/
*.pyc
.streamlit/secrets.toml
```

For deployment, configure the API key through Streamlit secrets or your hosting platform's environment variables.

---

## ⚠️ Important Notes

- The current implementation uses text-based PDF extraction. Scanned PDFs containing only images may require OCR.
- FAISS vector embeddings are maintained in application session state and are not permanently saved.
- A new PDF upload triggers document processing and vector index creation.
- Gemini API usage is subject to Google's API limits and pricing policies.
- Answers depend on the relevance and quality of the retrieved document context.
- The application is designed for experimentation and educational use.

---

## 🔮 Future Enhancements

- Support for multiple PDF uploads.
- Persistent vector database storage.
- OCR support for scanned documents.
- Advanced RAG with hybrid search.
- Cross-encoder reranking.
- Conversation memory management.
- Document summarization.
- PDF comparison and analysis.
- Support for additional LLM providers.
- Local LLM integration using Ollama.
- Advanced RAG evaluation using Recall@K, Precision@K, MRR and faithfulness metrics.

---

## 👩‍💻 Author

**Project:** DocuMind AI – Intelligent PDF Chatbot

**Category:** Artificial Intelligence | Generative AI | Retrieval-Augmented Generation

**Framework:** Streamlit + LangChain + FAISS + Gemini

---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐ on GitHub.

**DocuMind AI – Making Document Understanding Smarter with AI!**
