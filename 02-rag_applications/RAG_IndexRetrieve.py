from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
import hashlib
import os
from datetime import datetime
import requests
from tqdm import tqdm
import re
from bs4 import BeautifulSoup

client = OpenAI(api_key="")
pc = Pinecone(api_key="")

ENGINE = "text-embedding-3-small"
INDEX_NAME = "semantic-search-rag"
NAMESPACE = "default"


def get_embeddings(texts, engine=ENGINE):
    response = client.embeddings.create(
        model=engine,
        input=texts
    )
    return [data.embedding for data in response.data]

def get_embedding(text, engine=ENGINE):
    return get_embeddings([text], engine)[0]
    
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(name=INDEX_NAME)

def my_hash(s):
    return hashlib.md5(s.encode()).hexdigest()

def prepare_for_pinecone(texts, engine=ENGINE, urls=None):
    now = datetime.now()

    embeddings = get_embeddings(texts, engine=engine)

    responses = [
        (
            my_hash(text),
            embeddings,
            dict(
                text=text,
                date_uploaded=str(now)
            )
        )
        for text, embedding in zip(texts, embeddings)
    ]

    if urls and len(urls) == len(texts):
        for response, url in zip(responses, urls):
            response[-1]['url'] = url
    
    return responses

def upload_text_to_pinecone(texts, namespace=NAMESPACE, batch_size=None, show_progress_bar=False, urls=None):
    total_upserted=0
    if not batch_size:
        batch_size = len(texts)

    _range = range(0, len(texts), batch_size)
    for i in tqdm(_range) if show_progress_bar else _range:
        text_batch = texts[i:i+batch_size]  
        if urls:
            url_batch = urls[i:i+batch_size]
            prepared_texts = prepare_for_pinecone(text_batch, urls=url_batch)
        else:
            prepared_texts = prepare_for_pinecone(text_batch)

        total_upserted += index.upsert(
            vectors=prepared_texts,
            namespace=namespace
        )['upserted_count']

    return total_upserted


def query_from_picone(query, top_k=3, include_metadata=True):
    query_embedding = get_embedding(query, engine=ENGINE)
    
    response = index.query(
        vector=query_embedding,
        top_k=top_k,
        namespace=NAMESPACE,
        include_metadata=include_metadata
    )
    return response['matches']  


def delete_texts_from_pinecone(texts, namespace=NAMESPACE):

    hashes = [hashlib.md5(text.encode()).hexdigest() for text in texts]
    return index.delete(
        ids=hashes,
        namespace=namespace
    )
"""
base_url = "https://www.ssa.gov/faqs/en/"

#upload_text_to_pinecone(["train"], show_progress_bar=True)
#print(query_from_picone("car"))
#delete_texts_from_pinecone(["hi"])

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36 Edg/157.0.0.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

urls= ["https://www.ssa.gov/faqs/en/questions/KA-01951.html", "https://www.ssa.gov/faqs/en/questions/KA-10037.html", "https://www.ssa.gov/faqs/en/questions/KA-10018.html", "https://www.ssa.gov/faqs/en/questions/KA-01921.html", "https://www.ssa.gov/faqs/en/questions/KA-02083.html", "https://www.ssa.gov/faqs/en/questions/KA-01897.html", "https://www.ssa.gov/faqs/en/questions/KA-01891.html", "https://www.ssa.gov/faqs/en/questions/KA-02471.html"]

government_docs = []
for url in tqdm(urls):
    r = requests.get(url, headers=headers)
    soup = BeautifulSoup(r.content, "html.parser")
    body = soup.find('body').get_text()
    government_docs.append(dict(text=body, url=url))


BATCH_SIZE = 1
upload_text_to_pinecone(
texts=[g['text'] for g in government_docs],
urls=[g['url'] for g in government_docs],
batch_size=BATCH_SIZE,
show_progress_bar=True
)

print(index.describe_index_stats())
"""

query = "impuestos sobre beneficions del seguro social"

results = query_from_picone(query, top_k=3)
for result in results:
     print(result['metadata']['url'], result["score"])
