import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
import os
import tempfile

load_dotenv()

st.set_page_config(page_title="Study Assistant", page_icon="📚")
st.title("📚 AI Study Assistant")
st.caption("Upload your study materials and ask anything!")

llm = ChatGroq(model="llama-3.3-70b-versatile")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

prompt = PromptTemplate(
    template="""You are a helpful study assistant. Use ONLY the context below to answer.
If the answer is not in the context, say "I don't have enough information."
Always mention which document and page the information came from.

Previous conversation:
{chat_history}

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["chat_history", "context", "question"]
)

def format_history(chat_history):
    formatted = ""
    for msg in chat_history:
        if isinstance(msg, HumanMessage):
            formatted += f"Human: {msg.content}\n"
        else:
            formatted += f"Assistant: {msg.content}\n"
    return formatted

with st.sidebar:
    st.header("📁 Upload Study Materials")
    uploaded_files = st.file_uploader(
        "Upload your PDFs",
        type="pdf",
        accept_multiple_files=True
    )
    
    if uploaded_files and st.button("Process PDFs"):
        with st.spinner("Loading your study materials..."):
            all_chunks = []
            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_path = tmp_file.name
                
                loader = PyPDFLoader(tmp_path)
                pages = loader.load()
                chunks = splitter.split_documents(pages)
                all_chunks.extend(chunks)
                os.unlink(tmp_path)
            
            st.session_state.vector_store = FAISS.from_documents(all_chunks, embeddings)
            st.success(f"✅ Loaded {len(all_chunks)} chunks from {len(uploaded_files)} PDFs!")

for msg in st.session_state.chat_history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    else:
        with st.chat_message("assistant"):
            st.write(msg.content)

if question := st.chat_input("Ask anything about your study materials..."):
    with st.chat_message("user"):
        st.write(question)
    
    if st.session_state.vector_store is None:
        with st.chat_message("assistant"):
            st.write("Please upload your PDFs first using the sidebar!")
    else:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                docs = st.session_state.vector_store.similarity_search(question, k=3)
                
                context = ""
                for doc in docs:
                    page = doc.metadata.get('page', 0)
                    context += f"[Page {page}]\n{doc.page_content}\n\n"
                
                chain = prompt | llm | StrOutputParser()
                answer = chain.invoke({
                    "chat_history": format_history(st.session_state.chat_history),
                    "context": context,
                    "question": question
                })
                
                st.write(answer)
                
                with st.expander("📄 Sources"):
                    for doc in docs:
                        st.caption(f"Page {doc.metadata.get('page', 0)}: {doc.page_content[:200]}...")
        
        st.session_state.chat_history.append(HumanMessage(content=question))
        st.session_state.chat_history.append(AIMessage(content=answer))