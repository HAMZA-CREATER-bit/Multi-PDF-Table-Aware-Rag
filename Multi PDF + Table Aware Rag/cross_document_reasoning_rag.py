import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_deepseek import ChatDeepSeek
import camelot  # for table extraction

# -----------------------------
# Load and split PDF text
# -----------------------------
def load_pdf_text(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    return chunks

# -----------------------------
# Extract tables from PDF
# -----------------------------
def extract_tables(pdf_path):
    tables = camelot.read_pdf(pdf_path, pages='all')
    table_texts = []
    for table in tables:
        table_texts.append(table.df.to_string())
    return table_texts

# -----------------------------
# Create HuggingFace embeddings
# -----------------------------
def get_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
    return embeddings

# -----------------------------
# Create or load FAISS vector DB
# -----------------------------
def create_vectordb(texts, embeddings, index_path="faiss_crossdoc"):
    if os.path.exists(index_path):
        vectordb = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        vectordb = FAISS.from_texts(texts, embeddings)
        vectordb.save_local(index_path)
    return vectordb

# -----------------------------
# Create RetrievalQA chain
# -----------------------------
def create_qa_chain(vectordb):
    llm = ChatDeepSeek(model="deepseek-reasoner-r1-0528", temperature=0.7)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectordb.as_retriever(),
        chain_type="stuff"
    )
    return qa_chain

# -----------------------------
# Main execution
# -----------------------------
def main():
    pdf_files = ["companyA.pdf", "companyB.pdf"]  # Add all your PDFs here
    all_texts = []

    # Load text and tables from all PDFs
    for pdf in pdf_files:
        text_chunks = load_pdf_text(pdf)
        table_texts = extract_tables(pdf)
        all_texts.extend(text_chunks + table_texts)

    # Create embeddings and vector DB
    embeddings = get_embeddings()
    vectordb = create_vectordb(all_texts, embeddings)

    # Create QA chain
    qa_chain = create_qa_chain(vectordb)

    # Interactive CLI loop
    print("\n📘 Ask a question across multiple documents (type 'exit' to quit):\n")
    while True:
        query = input("You: ")
        if query.lower() == "exit":
            print("👋 Goodbye!")
            break
        try:
            answer = qa_chain.invoke({"query": query})
            print("\nAI:", answer["result"], "\n")
        except Exception as e:
            print("Error:", e)

if __name__ == "__main__":
    main()
