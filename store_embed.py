from pinecone import Pinecone, ServerlessSpec
import json
from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

load_dotenv()

Pinecone_api_key = os.getenv("PINECONE_API_KEY")
openaiapi_key = os.getenv("OPENAI_API_KEY")

pc = Pinecone(api_key=Pinecone_api_key)
client = OpenAI(api_key=openaiapi_key)

# Pinecone index setup
index_name = "new-chatbot"
if index_name not in [i.name for i in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(index_name)

with open("all_content_extracted.json", "r", encoding="utf-8") as f:
    content_list = json.load(f)


def chunk_content(content_list, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    all_chunks = []

    for i, item in enumerate(content_list):
        text = item.get("content", "")
        file_url = item.get("source_url", "")

        if isinstance(text, (list, dict)):
            text = json.dumps(text)

        if len(text) < 15: 
            continue

        chunks = splitter.split_text(text)
        for j, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{i}-{j}",
                "content": chunk,
                "file_url": file_url
            })

    # print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks

def embed_chunks(chunks):
    """
    Generate embeddings for all chunks
    """
    chunk_texts = [chunk["content"] for chunk in chunks]
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=chunk_texts
    )
    embeddings = [item.embedding for item in response.data]
    return embeddings


def store_chunks_in_pinecone(chunks, embeddings):
    """
    Upsert chunks with embeddings and metadata into Pinecone
    """
    vectors = []
    for chunk, embed in zip(chunks, embeddings):
        vectors.append({
            "id": f"chunk-{chunk['chunk_id']}",
            "values": embed,
            "metadata": {
                "file_url": chunk["file_url"],
                "chunk_id": chunk["chunk_id"],
                "content": chunk["content"]
            }
        })

    index.upsert(vectors=vectors)
    print(" Successfully stored all chunks in Pinecone")


def main():
    chunks = chunk_content(content_list)
    embeddings = embed_chunks(chunks)
    store_chunks_in_pinecone(chunks, embeddings)


if __name__ == "__main__":
    main()
