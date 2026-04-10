import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_DIR = "./chroma_db"
DATA_DIR = "./data/"

def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # If DB exists, skip the slow ingestion
    if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    
    print("--- INGESTING MULTI-DOCUMENT DATA LAKE ---")
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=400)
    
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {DATA_DIR}. Please add TICKER_10K_YEAR.pdf files.")

    for filepath in pdf_files:
        filename = os.path.basename(filepath)
        print(f"Processing: {filename}")
        
        # Extract metadata from filename (e.g., NVDA_10K_2026.pdf)
        parts = filename.replace(".pdf", "").split("_")
        ticker = parts[0].upper()
        
        loader = PyPDFLoader(filepath)
        docs = loader.load()
        chunks = splitter.split_documents(docs)
        
        # INJECT METADATA
        for chunk in chunks:
            chunk.metadata["ticker"] = ticker
            chunk.metadata["source"] = filename
            
        all_chunks.extend(chunks)
        
    vectorstore = Chroma.from_documents(
        documents=all_chunks, 
        embedding=embeddings, 
        persist_directory=DB_DIR
    )
    return vectorstore

if __name__ == "__main__":
    get_vectorstore()
    print("Database ready.")