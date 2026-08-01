import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

# ==========================================
# Load Environment Variables
# ==========================================

load_dotenv()

# ==========================================
# Streamlit Config
# ==========================================

st.set_page_config(
    page_title="RAG Document Chat",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Chat With Your Document")
st.write(
    "### Day 2 → Day 7: Complete RAG Pipeline"
)

# ==========================================
# Upload PDF
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)

if uploaded_file:

    # ==========================================
    # DAY 2 - PDF LOADING
    # ==========================================

    st.header("📄 Day 2: PDF Loading")

    pdf_reader = PdfReader(uploaded_file)

    text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text

    st.success("✅ PDF Loaded Successfully")

    st.write(f"Total Pages: {len(pdf_reader.pages)}")
    st.write(f"Total Characters: {len(text)}")

    st.subheader("Document Preview")

    st.text_area(
        "Preview",
        text[:1500],
        height=250
    )

    # ==========================================
    # DAY 3 - CHUNKING
    # ==========================================

    st.header("✂️ Day 3: Text Chunking")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    st.success("✅ Document Chunked Successfully")

    st.write(f"Total Chunks Created: {len(chunks)}")

    st.subheader("Chunk Preview")

    for i, chunk in enumerate(chunks[:3]):

        with st.expander(f"Chunk {i+1}"):

            st.write(chunk)

            st.write(
                f"Chunk Length: {len(chunk)} characters"
            )

    # ==========================================
    # DAY 4 - EMBEDDINGS
    # ==========================================

    st.header("🧠 Day 4: Embeddings")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    sample_embedding = embeddings.embed_query(
        chunks[0]
    )

    st.success("✅ Embeddings Generated Successfully")

    st.write(
        f"Embedding Dimension: {len(sample_embedding)}"
    )

    st.write(
        "Model: sentence-transformers/all-MiniLM-L6-v2"
    )

    st.subheader("First 10 Embedding Values")

    st.write(sample_embedding[:10])

    # ==========================================
    # DAY 5 - FAISS
    # ==========================================

    st.header("🗄️ Day 5: FAISS Vector Database")

    vector_store = FAISS.from_texts(
        chunks,
        embedding=embeddings
    )

    vector_store.save_local("faiss_index")

    st.success("✅ FAISS Vector Store Created")

    st.write(
        f"Stored Chunks: {len(chunks)}"
    )

    st.write(
        f"Indexed Vectors: {len(chunks)}"
    )

    # ==========================================
    # DAY 6 - RETRIEVAL
    # ==========================================

    st.header("🔍 Day 6: Retrieval")

    st.markdown("""
    **Try Questions**
    - What are the uses of Machine Learning?
    - What are the applications of Machine Learning?
    - What are the advantages of Machine Learning?
    - What are the disadvantages of Machine Learning?
    - Which programming languages are used?
    """)

    question = st.text_input(
        "Ask a question about the document"
    )

    if question:

        docs = vector_store.similarity_search(
            question,
            k=3
        )

        st.success("✅ Retrieval Completed")

        st.write(f"Question: {question}")

        context = ""

        st.subheader("Retrieved Chunks")

        for i, doc in enumerate(docs):

            with st.expander(
                f"Retrieved Chunk {i+1}"
            ):

                st.write(doc.page_content)

                st.write(
                    f"Chunk Length: {len(doc.page_content)}"
                )

            context += doc.page_content + "\n\n"

        # ==========================================
        # DAY 7 - GEMINI QUESTION ANSWERING
        # ==========================================

        st.header("🤖 Day 7: Gemini Question Answering")

        try:

            llm = ChatGoogleGenerativeAI(
                model="gemini-3.1-flash-lite-preview",
                temperature=0
            )

            prompt = f"""
You are a document question answering assistant.

Use ONLY the information provided in the context.

If the answer is not present in the context, reply:

"The answer is not available in the document."

Context:
{context}

Question:
{question}

Answer:
"""

            response = llm.invoke(prompt)

            st.success(
                "✅ Answer Generated Successfully"
            )

            st.subheader("Final Answer")

            answer = response.content

            if isinstance(answer, list):

                try:
                    answer = answer[0]["text"]
                except:
                    answer = str(answer)

            st.write(answer)

        except Exception as e:

            st.error("Gemini Error")

            st.code(str(e))

    # ==========================================
    # PROJECT SUMMARY
    # ==========================================

    st.header("🎯 Pipeline Summary")

    st.success("✅ Day 2: PDF Loading")
    st.success("✅ Day 3: Text Chunking")
    st.success("✅ Day 4: Embeddings")
    st.success("✅ Day 5: FAISS Vector Database")
    st.success("✅ Day 6: Retrieval")
    st.success("✅ Day 7: Gemini Question Answering")

    st.markdown(f"""
### Current RAG Pipeline

PDF Upload
⬇️
Text Extraction
⬇️
Chunking ({len(chunks)} chunks)
⬇️
Embeddings ({len(sample_embedding)} dimensions)
⬇️
FAISS Vector Store
⬇️
Similarity Search
⬇️
Retrieved Chunks
⬇️
Gemini Answer Generation
""")