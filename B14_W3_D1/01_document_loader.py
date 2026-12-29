from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the text file into LangChain Document objects
loader = TextLoader("/Users/anandhadineshvenkatesan/AV_Universe/CAIE_Social_Eagle_Course/social_eagle_ai_course/B14_W3_D1/sample.txt", encoding="utf-8")
documents = loader.load()

print(f"Loaded {len(documents)} document(s).")
print(f"Total characters: {len(documents[0].page_content)}\n")

# 2. Split into chunks
# chunk_size: max characters per chunk
# chunk_overlap: shared characters between consecutive chunks to preserve context
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
)
chunks = splitter.split_documents(documents)

print(f"Split into {len(chunks)} chunks:\n")
for i, chunk in enumerate(chunks, start=1):
    print(f"--- Chunk {i} (metadata: {chunk.metadata}) ---")
    print(chunk.page_content)
    print()