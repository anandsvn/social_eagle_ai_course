from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

load_dotenv()  # Loads OPENAI_API_KEY from .env

# 1. Load and split (same as Step 1)
loader = TextLoader("sample.txt", encoding="utf-8")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = splitter.split_documents(documents)

# 2. Initialize the LLM (temperature=0 for consistent extraction)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 3. Define allowed node types (our entity schema)
allowed_nodes = ["Person", "Location", "Organization", "Element", "Award", "Field"]

transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=allowed_nodes,
)

# 4. Extract graph documents from chunks
graph_documents = transformer.convert_to_graph_documents(chunks)

# 5. Inspect ONLY the extracted entities (nodes) for Step 2
for i, graph_doc in enumerate(graph_documents, start=1):
    print(f"=== Chunk {i} Entities ===")
    for node in graph_doc.nodes:
        print(f"  - id: {node.id!r} | type: {node.type}")
    print()