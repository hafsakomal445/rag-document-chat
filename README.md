# 📄 RAG Document Chatbot

A Retrieval-Augmented Generation (RAG) application that allows users to upload a PDF document and ask questions about its content. The system retrieves relevant information from the document using vector search and generates accurate answers using Google's Gemini model.

---

## 🚀 Project Overview

Large Language Models (LLMs) do not have access to private documents. This project solves that problem using **Retrieval-Augmented Generation (RAG)**.

The application:

1. Uploads a PDF document
2. Extracts text from the document
3. Splits the text into smaller chunks
4. Converts chunks into vector embeddings
5. Stores embeddings in a FAISS vector database
6. Retrieves relevant chunks based on the user's question
7. Uses Gemini to generate answers grounded in the document

---

## 🛠️ Technologies Used

- Python
- Streamlit
- LangChain
- FAISS
- Sentence Transformers
- Google Gemini
- PyPDF
- dotenv

---

## 📂 Project Structure

```text
rag-document-chat/
│
├── app.py
├── .env
├── .gitignore
├── requirements.txt
├── README.md
└── faiss_index/
```

---

## ⚙️ Features

### ✅ PDF Loading
- Upload PDF documents
- Extract text from all pages

### ✅ Text Chunking
- RecursiveCharacterTextSplitter
- Chunk Size: 1000
- Chunk Overlap: 200

### ✅ Embeddings
- Model: sentence-transformers/all-MiniLM-L6-v2
- Embedding Dimension: 384

### ✅ Vector Database
- FAISS Vector Store
- Fast similarity search

### ✅ Retrieval
- Retrieves top relevant chunks
- Displays retrieved content

### ✅ Gemini Question Answering
- Uses retrieved chunks as context
- Generates document-grounded answers
- Reduces hallucinations

---

## 🔄 RAG Pipeline

```text
PDF Upload
    ↓
Text Extraction
    ↓
Document Chunking
    ↓
Embeddings Generation
    ↓
FAISS Vector Database
    ↓
Similarity Search
    ↓
Retrieved Chunks
    ↓
Gemini
    ↓
Final Answer
```

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/hafsakomal445/rag-document-chat.git
cd rag-document-chat
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GOOGLE_API_KEY=YOUR_API_KEY
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

If Streamlit watcher causes issues:

```bash
streamlit run app.py --server.fileWatcherType none
```

---

## 🧪 Sample Questions

Test the chatbot with questions such as:

```text
What are the uses of Machine Learning?

What are the applications of Machine Learning?

What are the advantages of Machine Learning?

What are the disadvantages of Machine Learning?

Which programming languages are used in Machine Learning?
```

---

## 📊 Example Output

```text
Question:
What are the advantages of Machine Learning?

Retrieved Chunks:
- Relevant content from the document
- Supporting context
- Additional information

Final Answer:
Machine Learning provides automation, pattern recognition,
improved decision-making, and scalability according to the document.
```

---

## 🎯 Learning Outcomes

Through this project, I learned:

- Retrieval-Augmented Generation (RAG)
- Document Processing
- Text Chunking
- Vector Embeddings
- FAISS Vector Databases
- Similarity Search
- LangChain Integration
- Gemini API Integration
- Streamlit Application Development

---

## 📈 Future Improvements

- Multiple PDF support
- Chat history
- Conversation memory
- Hybrid search
- Better retrieval ranking
- Deployment on Streamlit Cloud

---

## 👩‍💻 Author

**Hafsa Komal**

- GitHub: https://github.com/hafsakomal445
- LinkedIn: www.linkedin.com/in/hafsakomal445

---

## 📜 License

This project is developed for educational and portfolio purposes.