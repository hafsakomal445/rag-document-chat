import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

st.set_page_config(
    page_title="RAG Document Chat",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG Document Chat")
st.write("### Days 2-6: PDF Loading → Chunking → Embeddings → FAISS → Retrieval")

uploaded_file = st.file_uploader(
    "Upload a PDF Document",
    type=["pdf"]
)

if uploaded_file:

    # ==================================================
    # DAY 2 - PDF LOADING
    # ==================================================

    st.header("📄 Day 2: PDF Loading")

    pdf_reader = PdfReader(uploaded_file)

    text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text

    st.success("✅ PDF Loaded Successfully!")

    st.write(f"**Total Pages:** {len(pdf_reader.pages)}")
    st.write(f"**Total Characters:** {len(text)}")

    st.subheader("Document Preview")

    st.text_area(
        "Extracted Text",
        text[:2000],
        height=250
    )

    # ==================================================
    # DAY 3 - TEXT CHUNKING
    # ==================================================

    st.header("✂️ Day 3: Text Chunking")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    st.success("✅ Document Chunked Successfully!")

    st.write(f"**Total Chunks Created:** {len(chunks)}")

    st.subheader("First 3 Chunks")

    for i, chunk in enumerate(chunks[:3]):

        with st.expander(f"Chunk {i+1}"):

            st.write(chunk)

            st.write(
                f"Chunk Length: {len(chunk)} characters"
            )

    # ==================================================
    # DAY 4 - EMBEDDINGS
    # ==================================================

    st.header("🧠 Day 4: Embeddings")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    sample_embedding = embeddings.embed_query(
        chunks[0]
    )

    st.success("✅ Embeddings Generated Successfully!")

    st.write(
        f"**Embedding Dimension:** {len(sample_embedding)}"
    )

    st.write(
        "**Model:** sentence-transformers/all-MiniLM-L6-v2"
    )

    st.subheader("First 10 Embedding Values")

    st.write(sample_embedding[:10])

    # ==================================================
    # DAY 5 - FAISS
    # ==================================================

    st.header("🗄️ Day 5: FAISS Vector Database")

    vector_store = FAISS.from_texts(
        chunks,
        embedding=embeddings
    )

    vector_store.save_local("faiss_index")

    st.success("✅ FAISS Vector Store Created Successfully!")

    st.write(
        f"**Chunks Stored:** {len(chunks)}"
    )

    st.write(
        f"**Vectors Indexed:** {len(chunks)}"
    )

    st.info(
        "FAISS index saved locally in the 'faiss_index' folder."
    )

    # ==================================================
    # DAY 6 - RETRIEVAL
    # ==================================================

    st.header("🔍 Day 6: Document Retrieval")

    st.markdown("""
    **Try Questions Like:**
    - What are the uses of Machine Learning?
    - What are the advantages of Machine Learning?
    - What are the disadvantages of Machine Learning?
    - Which programming languages are used in Machine Learning?
    - Which companies use Machine Learning?
    """)

    question = st.text_input(
        "Ask a question about the document"
    )

    if question:

        docs = vector_store.similarity_search(
            question,
            k=3
        )

        st.success("✅ Retrieval Completed!")

        st.write(f"**Question:** {question}")

        st.write(
            f"**Retrieved Chunks:** {len(docs)}"
        )

        for i, doc in enumerate(docs):

            st.subheader(
                f"Retrieved Chunk {i+1}"
            )

            st.write(doc.page_content)

            st.write(
                f"Chunk Length: {len(doc.page_content)}"
            )

            st.divider()

    # ==================================================
    # PROJECT SUMMARY
    # ==================================================

    st.header("🎯 Pipeline Summary")

    st.success("✅ Day 2: PDF Loading Complete")
    st.success("✅ Day 3: Text Chunking Complete")
    st.success("✅ Day 4: Embeddings Complete")
    st.success("✅ Day 5: FAISS Vector Database Complete")
    st.success("✅ Day 6: Retrieval Complete")

    st.markdown(f"""
### Current Pipeline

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
""")