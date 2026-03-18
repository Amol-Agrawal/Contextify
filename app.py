# --- Libraries ---
import time
import streamlit as st
from PyPDF2 import PdfReader
import google.generativeai as genai

from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import MessagesPlaceholder
from langchain.chains.history_aware_retriever import create_history_aware_retriever

# --- Page Configuration ---
st.set_page_config(
    page_title="Smart PDF Summarizer", 
    page_icon="📄", 
    layout="wide"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main-header {
        padding: 1.5rem 0;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin: -1rem -1rem 1.5rem -1rem;
        border-radius: 0 0 10px 10px;
    }
    .main-header h1 {
        font-size: 1.8rem;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        font-size: 0.9rem;
        margin: 0;
        opacity: 0.9;
    }
    .tech-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        background: #f0f2f6;
        color: #262730;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 500;
        margin: 0.2rem;
    }
    .footer-info {
        text-align: center;
        padding: 1rem;
        margin-top: 2rem;
        border-top: 1px solid #e1e5e9;
        color: #666;
        font-size: 0.85rem;
    }
    .linkedin-icon {
        color: #0077B5;
        font-weight: bold;
        text-decoration: none;
    }
    .processing-text {
        color: #666;
        font-size: 0.9rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# --- API Keys ---
GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]

# --- Configure Services ---
genai.configure(api_key=GOOGLE_API_KEY)

# --- Pinecone Setup ---
index_name = "smart-pdf-summarizer"
pc = Pinecone(api_key=PINECONE_API_KEY)

if index_name not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(index_name)

# --- AI Models ---
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-exp", 
    temperature=0.3,
    google_api_key=GOOGLE_API_KEY
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': False}
)

# --- Core Functions ---
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        reader = PdfReader(pdf)
        for page in reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return splitter.split_text(text)

def clear_pinecone_index():
    """Clear all vectors from the Pinecone index using multiple methods"""
    try:
        # Method 1: Try to get index stats first
        stats = index.describe_index_stats()
        
        # Method 2: If there are vectors, delete them all
        if stats.get('total_vector_count', 0) > 0:
            # Try different deletion methods
            try:
                # First try: delete all from default namespace
                index.delete(delete_all=True, namespace="")
            except:
                try:
                    # Second try: delete all without namespace specification
                    index.delete(delete_all=True)
                except:
                    # Third try: delete by listing all namespaces
                    namespaces = stats.get('namespaces', {})
                    for namespace_name in namespaces.keys():
                        try:
                            if namespace_name == '':
                                index.delete(delete_all=True, namespace="")
                            else:
                                index.delete(delete_all=True, namespace=namespace_name)
                        except:
                            continue
        
        # Wait for deletion to propagate
        time.sleep(3)
        return True
        
    except Exception as e:
        # If all methods fail, we'll proceed anyway as the index might be empty
        st.warning(f"Note: {str(e)[:100]}... (continuing anyway)")
        return True

def get_vector_store(text_chunks):
    # Clear all previous vectors first
    clear_pinecone_index()
    
    vectorstore = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
        pinecone_api_key=PINECONE_API_KEY,
        namespace=""  # Use default namespace explicitly
    )
    
    batch_size = 25
    total_batches = (len(text_chunks) + batch_size - 1) // batch_size
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i in range(0, len(text_chunks), batch_size):
        batch = text_chunks[i:i+batch_size]
        vectorstore.add_texts(batch)
        current_batch = i // batch_size + 1
        progress_bar.progress(current_batch / total_batches)
        status_text.markdown(f'<p class="processing-text">Processing batch {current_batch} of {total_batches}</p>', unsafe_allow_html=True)
        time.sleep(1)
    
    status_text.empty()
    time.sleep(2)
    
    return vectorstore

def get_doc_chain():
    prompt_template = """
    You are an expert document analysis assistant. Analyze the provided context and deliver precise, well-structured responses.
    If information is not available in the document, clearly state "Information not found in the provided document."
    
    Context: {context}
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", prompt_template),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])
    return create_stuff_documents_chain(llm=llm, prompt=prompt)

def get_retriever():
    vectorstore = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
        pinecone_api_key=PINECONE_API_KEY,
        namespace=""  # Use default namespace explicitly
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", "Reformulate the question to be standalone based on chat history. Do not answer, only reformulate."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    return create_history_aware_retriever(llm=llm, retriever=retriever, prompt=contextualize_q_prompt)

def user_input(user_question, conversation_history=None):
    if conversation_history is None:
        conversation_history = []

    retriever = get_retriever()
    doc_chain = get_doc_chain()
    retrieval_chain = create_retrieval_chain(retriever, doc_chain)

    response = retrieval_chain.invoke({
        "input": user_question,
        "chat_history": conversation_history
    })
    return response["answer"]

# --- Main Application ---
def main():
    # Initialize session state variables
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []
    if "pdfs_processed" not in st.session_state:
        st.session_state.pdfs_processed = False

    # Header Section
    st.markdown("""
    <div class="main-header">
        <h1>Smart PDF Summarizer with Q&A</h1>
        <p>Advanced document analysis using RAG architecture with HuggingFace vectors and Gemini AI</p>
    </div>
    """, unsafe_allow_html=True)

    # Main Layout
    col1, col2 = st.columns([1, 2])
    
    with col1:
        # Document Upload Section
        st.subheader("Upload PDF")
        st.write("You can upload multiple PDFs")
        
        pdf_docs = st.file_uploader(
            "Select PDF documents", 
            type="pdf", 
            accept_multiple_files=True,
            label_visibility="collapsed"
        )
        
        # Show upload new PDFs button if already processed
        if st.session_state.pdfs_processed:
            if st.button("🔄 Upload New PDFs", use_container_width=True):
                st.session_state.messages = []
                st.session_state.conversation_history = []
                st.session_state.pdfs_processed = False
                st.rerun()
        
        if st.button("Submit & Process", type="primary", use_container_width=True):
            if pdf_docs:
                with st.spinner("Processing documents..."):
                    try:
                        # Clear all previous data
                        st.session_state.messages = []
                        st.session_state.conversation_history = []
                        st.session_state.pdfs_processed = False
                        
                        # Extract text from PDFs
                        raw_text = get_pdf_text(pdf_docs)
                        if not raw_text.strip():
                            st.error("No readable content found in PDFs.")
                            return
                            
                        text_chunks = get_text_chunks(raw_text)
                        st.write(f"Generated {len(text_chunks)} text segments from your PDFs")
                        
                        # Process and store vectors
                        vectorstore = get_vector_store(text_chunks)
                        
                        if vectorstore is not None:
                            st.session_state.pdfs_processed = True
                            st.success("Documents processed successfully!")
                        else:
                            st.error("Failed to process PDFs. Please try again.")
                        
                    except Exception as e:
                        st.error(f"Processing failed: {str(e)}")
            else:
                st.warning("Please select PDF files")

        # Technology Stack
        st.markdown("---")
        st.write("**Technology Stack:**")
        st.markdown("""
        <div>
            <span class="tech-badge">Gemini 2.0 Flash</span>
            <span class="tech-badge">HuggingFace Vectors</span>
            <span class="tech-badge">Pinecone DB</span>
            <span class="tech-badge">LangChain RAG</span>
            <span class="tech-badge">Streamlit</span>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Chat Interface Header
        st.subheader("💬 Ask Questions")
        
        if not st.session_state.pdfs_processed:
            st.write("👈 Please upload and process PDF documents first to start asking questions.")
        
        # Display chat history
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        # User input
        user_question = st.chat_input("Ask a Question from the PDF Files", disabled=not st.session_state.pdfs_processed)

        if user_question and st.session_state.pdfs_processed:
            # Add user message to chat
            st.session_state.messages.append({"role": "user", "content": user_question})
            
            with st.chat_message("user"):
                st.markdown(user_question)

            try:
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing documents..."):
                        response = user_input(user_question, st.session_state.conversation_history)
                    st.markdown(response)

                # Update session state
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.session_state.conversation_history.append(HumanMessage(content=user_question))
                st.session_state.conversation_history.append(AIMessage(content=response))
                
            except Exception as e:
                st.error(f"Analysis error: {str(e)}")
        elif user_question and not st.session_state.pdfs_processed:
            st.warning("Please upload and process documents first.")

    # Footer with creator info
    st.markdown("""
    <div class="footer-info">
        Created by <a href="https://www.linkedin.com/in/rishabh-pandey-83b584211/" target="_blank" class="linkedin-icon">Rishabh Pandey</a> | Contact for assistance or collaboration
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
