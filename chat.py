import os
from openai import OpenAI
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()

PINECONE_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")



pc = Pinecone(api_key=PINECONE_KEY)
index = pc.Index("new-chatbot")
client = OpenAI(api_key=OPENAI_KEY)

def build_clean_prompt(chunks, query):
    """
    Build the RAG prompt, including file_url for each chunk
    """
    # Include file_url in context so LLM can cite sources
    context_text = "\n\n".join([f"{c['content']}\nSource: {c['file_url']}" for c in chunks])

    return f"""
You are a retrieval-augmented assistant.

Rules:
1. Answer questions ONLY using the provided context chunks.
2. You may combine information from multiple chunks to generate a complete answer, but do NOT use any knowledge not present in the chunks.
3. For each fact, cite the source file_url.
4. If after combining all chunks the answer cannot be determined, reply exactly:
   "I cannot answer because the required information is not in the provided documents."

Question: {query}
Context:
{context_text}


FINAL ANSWER:
"""

def retrieve_relevant_chunks(query, top_k=10):
    """
    Query Pinecone index and return chunks with content + file_url
    """
    # Get embedding for the query
    embedding_response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    query_embedding = embedding_response.data[0].embedding

    # Query Pinecone index
    pinecone_response = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    matches = pinecone_response.get("matches", [])

    chunks = []
    for m in matches:
        metadata = m.get("metadata", {})
        content = metadata.get("content", "")
        file_url = metadata.get("file_url", "")
        chunks.append({"content": content, "file_url": file_url})
    # reranked_result = pc.inference.rerank(model="pinecone-rerank-v0",top_n=3,query=query,documents=chunks,return_documents=True)
    # print(reranked_result)
    return chunks


def chatbot_loop():
    print("\nChatbot ready! Type 'exit' to quit.\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            print("\nChatbot session ended.")
            break

        chunks = retrieve_relevant_chunks(query)

        if not chunks:
            print("Bot: No matching content found in the documents.\n")
            continue

        # Build prompt including content + file_url
        prompt = build_clean_prompt(chunks, query)

        # Generate answer using GPT-4o-mini
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )

        answer = response.choices[0].message.content
        print("\nBot:", answer, "\n")


if __name__ == "__main__":
    chatbot_loop()
