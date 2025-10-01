import os
import time
from pathlib import Path
from dotenv import load_dotenv
from tqdm.auto import tqdm
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

# Load environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = "us-east-1"
PINECONE_INDEX_NAME = "medicalindex"

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY  # Set OpenAI key

UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)
spec = ServerlessSpec(cloud="aws", region=PINECONE_ENV)
existing_indexes = [i["name"] for i in pc.list_indexes()]

# Create index if it doesn't exist
if PINECONE_INDEX_NAME not in existing_indexes:
    print(f"Creating Pinecone index '{PINECONE_INDEX_NAME}'...")
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=1536,  # Matches OpenAI text-embedding-3-small
        metric="dotproduct",
        spec=spec
    )
    # Wait until index is ready
    while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
        time.sleep(1)
    print("Index created and ready!")

index = pc.Index(PINECONE_INDEX_NAME)

def load_vectorstore(uploaded_files):
    """
    Load PDFs, split into chunks, embed using OpenAI, and upsert to Pinecone
    """
    embed_model = OpenAIEmbeddings(model="text-embedding-3-small")  # 1536-dim

    # Save uploaded PDFs locally
    file_paths = []
    for file in uploaded_files:
        save_path = Path(UPLOAD_DIR) / file.filename
        with open(save_path, "wb") as f:
            f.write(file.file.read())
        file_paths.append(str(save_path))

    # Process each PDF
    for file_path in file_paths:
        print(f"Processing {file_path} ...")
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        # Split documents into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)

        # Prepare embeddings and metadata
        vectors_to_upsert = []
        for i, chunk in enumerate(chunks):
            vector = embed_model.embed_query(chunk.page_content)
            metadata = chunk.metadata.copy()
            metadata["text"] = chunk.page_content  # Important: store content in metadata
            metadata["source"] = Path(file_path).name
            vector_id = f"{Path(file_path).stem}-{i}"
            vectors_to_upsert.append((vector_id, vector, metadata))

        print(f"🔍 Embedding {len(chunks)} chunks and uploading to Pinecone...")
        batch_size = 50
        for i in tqdm(range(0, len(vectors_to_upsert), batch_size), desc="Upserting to Pinecone"):
            batch = vectors_to_upsert[i:i+batch_size]
            index.upsert(vectors=batch)

        print(f"✅ Upload complete for {file_path}")
