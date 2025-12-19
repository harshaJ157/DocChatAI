import streamlit as st
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ----------------------------------
# LOAD ENV VARIABLES
# ----------------------------------
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key not found. Please set it in .env file.")
    st.stop()


# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="DocChat AI",
    layout="wide"
)


# ----------------------------------
# CUSTOM UI
# ----------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #00ff41;
}
header { visibility: hidden; }
.stChatInput input {
    background-color: #262730 !important;
    color: white !important;
    border: 1px solid #4CAF50;
}
</style>
""", unsafe_allow_html=True)

st.title("📄 DocChat AI")
st.caption("Upload a PDF and chat strictly with its content")


# ----------------------------------
# LOAD LLM
# ----------------------------------
llm = ChatGroq(
    groq_api_key=api_key,
    model_name="llama-3.1-8b-instant"
)

st.success("Groq API key loaded securely ✅")


# ----------------------------------
# PDF UPLOAD
# ----------------------------------
uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    if st.button("Initialize Intelligence"):
        with st.spinner("Reading and indexing document..."):

            # 1. Load PDF
            loader = PyPDFLoader("temp.pdf")
            documents = loader.load()

            # 2. Split text
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = splitter.split_documents(documents)

            # 3. Embeddings
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            # 4. Vector store
            vectorstore = FAISS.from_documents(
                documents=chunks,
                embedding=embeddings
            )

            st.session_state.retriever = vectorstore.as_retriever()
            st.success("System Ready! Ask questions below 👇")


# ----------------------------------
# CHAT INTERFACE
# ----------------------------------
if "retriever" in st.session_state:
    query = st.chat_input("Ask a question from the document...")

    if query:
        st.chat_message("user").write(query)

        prompt = ChatPromptTemplate.from_template("""
        Answer the question using ONLY the context.
        If the answer is not present, say "I don't know".

        Context:
        {context}

        Question:
        {question}
        """)

        chain = (
            {
                "context": st.session_state.retriever,
                "question": lambda x: x
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        answer = chain.invoke(query)
        st.chat_message("assistant").write(answer)

        # Evidence
        docs = st.session_state.retriever.invoke(query)

        with st.expander("🔍 Source Evidence"):
            for i, doc in enumerate(docs):
                st.info(
                    f"Source {i+1} (Page {doc.metadata.get('page', 'N/A')}):\n"
                    f"{doc.page_content[:300]}..."
                )
