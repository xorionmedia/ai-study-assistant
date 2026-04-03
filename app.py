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

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

PDF_FOLDER = "."

def load_all_pdfs():
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    for file in os.listdir(PDF_FOLDER):
        if file.endswith(".pdf"):
            print(f"Loading: {file}")
            loader = PyPDFLoader(os.path.join(PDF_FOLDER, file))
            pages = loader.load()
            chunks = splitter.split_documents(pages)
            all_chunks.extend(chunks)
            print(f"  → {len(chunks)} chunks")

    return all_chunks

def build_vectorstore():
    print("Loading all files...")
    chunks = load_all_pdfs()
    print(f"\nTotal chunks: {len(chunks)}")
    print("\nBuilding vector store...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local("all_subjects_vectors")
    print("Vector store saved!")
    return vector_store

def load_vector_store():
    if os.path.exists("all_subjects_vectors"):
        print("Loading existing vector store...")
        return FAISS.load_local(
            "all_subjects_vectors",
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        return build_vectorstore()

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

def answer_question(question, chat_history, vector_store):
    docs = vector_store.similarity_search(question, k=3)

    context = ""
    for doc in docs:
        source = doc.metadata.get('source', 'Unknown')
        page = doc.metadata.get('page', 0)
        context += f"[{source} - Page {page}]\n{doc.page_content}\n\n"

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "chat_history": format_history(chat_history),
        "context": context,
        "question": question
    })

    return answer

vector_store = load_vector_store()
chat_history = []

print("\nStudy Assistant ready! Ask anything across all your subjects.")
print("Type 'quit' to exit\n")

while True:
    question = input("You: ")

    if question.lower() == "quit":
        break

    answer = answer_question(question, chat_history, vector_store)
    print(f"\nAssistant: {answer}\n")

    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=answer))