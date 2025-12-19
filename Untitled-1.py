import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

# Set up the Page Config (The "Hot" Look starts here)
st.set_page_config(page_title="DocuMind", layout="wide")

# 1. THE "HOT BUTTON" UI (Custom CSS)
# This hides the default Streamlit menus and adds your own 'hacker' vibe
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: #00ff41;
    }
    .stChatInput input {
        background-color: #262730 !important;
        color: white !important;
        border: 1px solid #4CAF50;
    }
    /* Hide default header */
    header {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

st.title("⚡ NeuralDoc Processor")
st.caption("Upload a PDF. I'll read it, index it, and let you chat with it.")

# 2. SETUP GROQ (The Free Brain)
# You need a free API key from https://console.groq.com/keys
api_key = st.text_input("Enter Groq API Key:", type="password")

if api_key:
    llm = ChatGroq(groq_api_key=api_key, model_name="llama3-8b-8192")

    # 3. FILE UPLOADER
    uploaded_file = st.file_uploader("Drop your PDF here", type="pdf")

    if uploaded_file:
        # Save file temporarily to process it
        with open("temp.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())

        if st.button("Initialize Intelligence"):
            with st.spinner("Crunching data..."):
                # A. Read the PDF
                loader = PyPDFLoader("temp.pdf")
                docs = loader.load()

                # B. Split into chunks (Engineering part!)
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                final_documents = text_splitter.split_documents(docs)

                # C. Embed & Store in Vector DB (The "Memory")
                # Using free HuggingFace embeddings running LOCALLY on your laptop
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                
                # Create vector store
                vectorstore = Chroma.from_documents(documents=final_documents, embedding=embeddings)
                
                # Save retrieval engine in session state so we don't reload every time
                st.session_state.retriever = vectorstore.as_retriever()
                st.success("System Online. Ready for queries.")

# 4. CHAT INTERFACE
if 'retriever' in st.session_state:
    query = st.chat_input("Ask something about the document...")
    
    if query:
        # Display user message
        st.chat_message("user").write(query)

        # Retrieve relevant chunks
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=st.session_state.retriever,
            return_source_documents=True # CRITICAL: This allows us to show the "source"
        )
        
        response = qa_chain.invoke({"query": query})
        answer = response['result']
        source_docs = response['source_documents']

        # Display AI message
        st.chat_message("assistant").write(answer)

        # 5. THE "BEHIND IT" FEATURE (Evidence)
        # This expands to show the raw data the AI used. Professors love this.
        with st.expander("🔍 View Logic & Source Evidence"):
            st.write("I analyzed the following chunks from your PDF to generate this answer:")
            for i, doc in enumerate(source_docs):
                st.info(f"Source {i+1} (Page {doc.metadata['page']}): {doc.page_content[:200]}...")