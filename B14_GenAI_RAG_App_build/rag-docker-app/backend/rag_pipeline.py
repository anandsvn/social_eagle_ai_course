import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


def build_vector_store_from_bytes(
    file_bytes: bytes,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
):
    """Chunk the PDF with the given settings and return (vector_store, num_chunks)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks = splitter.split_documents(documents)

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vector_store = FAISS.from_documents(chunks, embeddings)

        return vector_store, len(chunks)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def ask_question(
    vector_store,
    question: str,
    k: int = 4,
    temperature: float = 0.0,
):
    """Run RAG using dynamic k and temperature values, returning answer + source chunks."""
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=temperature)

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant answering questions about the uploaded document.
Use the context below to answer the question clearly and concisely.
If the context mentions related details, summarize them to answer the user.
Only say "I cannot find that in the uploaded PDF." if the context is completely empty or unrelated.

Context:
{context}

Question: {question}
Answer:"""
    )

    retrieved_docs = retriever.invoke(question)

    rag_chain = (
        {"context": lambda _: format_docs(retrieved_docs), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    answer = rag_chain.invoke(question)
    sources = [
        {
            "page": doc.metadata.get("page", "N/A"),
            "preview": doc.page_content[:250],
        }
        for doc in retrieved_docs
    ]
    return answer, sources
