from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

load_dotenv()

# 1. Load & split (larger chunk_size keeps pronouns with their subject)
loader = TextLoader("sample.txt", encoding="utf-8")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

# 2. Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 3. Define both allowed nodes AND allowed relationships
#allowed_nodes = ["Person", "Location", "Organization", "Element", "Award", "Field"]
# allowed_relationships = [
#     "BORN_IN",
#     "MOVED_TO",
#     "STUDIED_AT",
#     "MARRIED_TO",
#     "DISCOVERED",
#     "WON",
#     "RESEARCHED",
#     "LOCATED_IN",
# ]

transformer = LLMGraphTransformer(
    llm=llm
    #,
    #allowed_nodes=allowed_nodes,
    #allowed_relationships=allowed_relationships,
)

# 4. Extract GraphDocuments
graph_documents = transformer.convert_to_graph_documents(chunks)

# 5. Inspect the mapped relationships
for i, graph_doc in enumerate(graph_documents, start=1):
    print(f"=== Chunk {i} ===")
    print(f"Nodes ({len(graph_doc.nodes)}): {[f'{n.id} ({n.type})' for n in graph_doc.nodes]}\n")
    print(f"Relationships ({len(graph_doc.relationships)}):")
    for rel in graph_doc.relationships:
        print(
            f"  ({rel.source.id} :{rel.source.type}) "
            f"--[{rel.type}]--> "
            f"({rel.target.id} :{rel.target.type})"
        )
    print()