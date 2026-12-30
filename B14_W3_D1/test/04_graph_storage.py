import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph

load_dotenv()

# 1. Load & split
loader = TextLoader("sample.txt", encoding="utf-8")
documents = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

# 2. Extract GraphDocuments
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
transformer = LLMGraphTransformer(
    llm=llm
    #,
    #allowed_nodes=["Person", "Location", "Organization", "Element", "Award", "Field"],
    #allowed_relationships=[
    #    "BORN_IN", "MOVED_TO", "STUDIED_AT", "MARRIED_TO",
    #    "DISCOVERED", "WON", "RESEARCHED", "LOCATED_IN",
    #],
)
graph_documents = transformer.convert_to_graph_documents(chunks)

# 3. Connect to Neo4j AuraDB
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
)

# 4. Store the graph in Neo4j
# baseEntityLabel=True adds a shared `__Entity__` label for faster indexing/lookups
# include_source=True stores the source Document chunk and links it via `MENTIONS`
graph.add_graph_documents(
    graph_documents,
    baseEntityLabel=True,
    include_source=True,
)

# 5. Refresh and inspect the stored schema in Neo4j
graph.refresh_schema()
print("=== Stored Neo4j Schema ===")
print(graph.schema)