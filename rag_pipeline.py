# ============================================================
# RAG PIPELINE — EnergiQ: Intelligent Energy QA System
# ============================================================

import os
from dotenv import load_dotenv
import pypdf

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document

load_dotenv()

# ── Konfigurasi ────────────────────────────────────────────────────────
DATA_PATH = "data/energy_knowledge_base.txt"
SYSTEM_PROMPT_PATH = "system_prompt.txt"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "llama-3.3-70b-versatile"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K_RESULTS = 4

# ── Load System Prompt dari File ───────────────────────────────────────
def load_system_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

SYSTEM_PROMPT_TEMPLATE = load_system_prompt(SYSTEM_PROMPT_PATH)

# ── Singleton/Cached Helpers ──────────────────────────────────────────
# Untuk menghemat memori, kita gunakan embedding model yang sama.
_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    return _embeddings

# ── Fungsi Load Base Chunks ──────────────────────────────────────────
def get_base_chunks():
    loader = TextLoader(DATA_PATH, encoding="utf-8")
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n---\n", "\n\n", "\n", " "]
    )
    return splitter.split_documents(documents)

# ── Fungsi Build RAG Pipeline Baseline ──────────────────────────────────
def build_rag_pipeline():
    """
    Membangun RAG pipeline default menggunakan basis pengetahuan energi lokal.
    """
    chunks = get_base_chunks()
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS}
    )
    
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0.3,
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    prompt = PromptTemplate(
        template=SYSTEM_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    return chain, len(chunks)

# ── Fungsi Build RAG Pipeline untuk PDF ──────────────────────────────────
def build_pdf_rag_pipeline(pdf_file, merge_with_base=False):
    """
    Mengekstrak teks dari PDF, memotongnya menjadi chunks,
    lalu membangun RAG pipeline khusus untuk dokumen tersebut.
    
    Args:
        pdf_file: File-like object dari Streamlit file uploader.
        merge_with_base: Jika True, gabungkan basis data lokal dengan dokumen baru.
    """
    # 1. Ekstrak teks dari PDF menggunakan pypdf
    pdf_reader = pypdf.PdfReader(pdf_file)
    pdf_text = ""
    for page_num, page in enumerate(pdf_reader.pages, 1):
        extracted = page.extract_text()
        if extracted:
            pdf_text += f"\n--- Halaman {page_num} ---\n{extracted}\n"
            
    # 2. Bungkus sebagai Document
    metadata = {"source": pdf_file.name}
    doc = Document(page_content=pdf_text, metadata=metadata)
    
    # 3. Potong teks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n---\n", "\n\n", "\n", " "]
    )
    pdf_chunks = splitter.split_documents([doc])
    
    # 4. Kumpulkan chunks yang akan diindeks
    if merge_with_base:
        base_chunks = get_base_chunks()
        # Berikan metadata sumber berbeda
        for chunk in base_chunks:
            if "source" not in chunk.metadata:
                chunk.metadata["source"] = "Knowledge Base"
        for chunk in pdf_chunks:
            chunk.metadata["source"] = pdf_file.name
        final_chunks = base_chunks + pdf_chunks
    else:
        for chunk in pdf_chunks:
            chunk.metadata["source"] = pdf_file.name
        final_chunks = pdf_chunks
        
    # 5. Bangun vectorstore
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(final_chunks, embeddings)
    
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": min(TOP_K_RESULTS, len(final_chunks))}
    )
    
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0.3,
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    prompt = PromptTemplate(
        template=SYSTEM_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    return chain, len(pdf_chunks), pdf_text

# ── Fungsi Ringkas Dokumen secara Langsung ──────────────────────────────
def summarize_text(text: str) -> str:
    """
    Meringkas teks menggunakan model LLM Groq secara langsung.
    """
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0.3,
        api_key=os.getenv("GROQ_API_KEY")
    )
    # Potong teks jika terlalu panjang (misal batasi ke 15,000 karakter)
    truncated_text = text[:15000]
    prompt = (
        "Kamu adalah asisten analis energi (EnergiQ). Ringkas dokumen berikut secara komprehensif, "
        "jelaskan tujuan dokumen, dan sebutkan 5-10 poin penting/rekomendasi utama dari dokumen ini. "
        "Gunakan Bahasa Indonesia yang profesional dan format markdown terstruktur dengan sub-heading dan poin-poin.\n\n"
        f"Dokumen:\n{truncated_text}\n\nRingkasan:"
    )
    response = llm.invoke(prompt)
    return response.content
