import os
import re
import uuid
import time
import requests
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

def extract_text_from_pdf(file_path: str) -> str:
    text = ""
    try:
        reader = PdfReader(file_path)
        num_pages = len(reader.pages)
        
        for i in range(num_pages):
            print(f"  -> Extracting text from page {i+1}/{num_pages}...", end="\r")
            
            try:
                page = reader.pages[i]
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"   
            except Exception as page_error:
                print(f"\nError extracting text from page {i+1}: {page_error}")
                continue 
        print()
    
    except Exception as e:
        print(f"\nCritical error opening or reading PDF {file_path}: {e}")
        
    return text

def create_chunks(text: str, max_chars: int = 500) -> list[str]:
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', text)
    lines = text.split('\n')
    chunks = []
    current_chunk = ""

    for line in lines:
        line = line.strip()
        if not line or re.match(r'^[-=_.*+]+$', line) or line.isdigit():
            continue
        
        if len(current_chunk) + len(line) > max_chars:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = line + "\n"
        else:
            current_chunk += line + "\n"

    if current_chunk.strip():
        chunks.append(current_chunk.strip())
        
    return chunks

def ingest_pdfs(client: QdrantClient, collection_name: str, embedding_model: str, pdf_folder: str):
    print(f"Checking dimensions for model '{embedding_model}'...")
    try:
        res = requests.post(
            "http://localhost:11434/api/embeddings",
            json={"model": embedding_model, "prompt": "test_dimension"},
            timeout=15
        )
        res.raise_for_status()
        test_embedding = res.json()["embedding"]
        model_size = len(test_embedding) 
        print(f"  -> Detected embedding size: {model_size}")
    except Exception as e:
        print(f"\nError connecting to Ollama for model '{embedding_model}'.")
        print("Verify the model name with 'ollama list' and ensure Ollama is running.")
        print(f"Details: {e}")
        return

    if not client.collection_exists(collection_name=collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=model_size, distance=Distance.COSINE),
        )
        print(f"Created new collection: '{collection_name}' with dynamic size {model_size}")
    else:
        print(f"Collection '{collection_name}' already exists. Checking for new documents...")

    if not os.path.exists(pdf_folder):
        os.makedirs(pdf_folder)
        print(f"Created '{pdf_folder}' folder. Please add PDFs and re-run.")
        return

    pdf_files = [f for f in os.listdir(pdf_folder) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"No PDF files found in '{pdf_folder}'.")
        return

    print(f"Found {len(pdf_files)} PDF files in folder.\n")

    for idx, pdf_name in enumerate(pdf_files, 1):
        search_existing = client.scroll(
            collection_name=collection_name,
            scroll_filter={
                "must": [
                    {"key": "source_file", "match": {"value": pdf_name}}
                ]
            },
            limit=1
        )
        
        if search_existing[0]: 
            print(f"[{idx}/{len(pdf_files)}]'{pdf_name}' is already indexed. Skipping.")
            continue

        print(f"[{idx}/{len(pdf_files)}] Processing new document: {pdf_name}")
        file_path = os.path.join(pdf_folder, pdf_name)
        
        full_text = extract_text_from_pdf(file_path)
        chunks = create_chunks(full_text)
        print(f"  -> Generated {len(chunks)} chunks.")
        
        points = []
        for chunk_idx, chunk in enumerate(chunks, 1):
            if not chunk or len(chunk.strip()) < 15:
                continue
                
            print(f"  -> Generating embedding for chunk {chunk_idx}/{len(chunks)}...", end="\r")
            
            retries = 3
            for attempt in range(retries):
                try:
                    payload_data = {
                        "model": embedding_model, 
                        "prompt": chunk.strip(),
                        "input": chunk.strip() 
                    }
                    
                    response = requests.post(
                        "http://localhost:11434/api/embeddings",
                        json=payload_data,
                        timeout=30
                    )
                    
                    if response.status_code != 200:
                        print(f"\n Ollama Error {response.status_code}: {response.text}")
                        
                    response.raise_for_status()
                    embedding = response.json()["embedding"]
                    
                    payload = {
                        "source_file": pdf_name,
                        "content": chunk
                    }
                    
                    points.append(PointStruct(
                        id=str(uuid.uuid4()), 
                        vector=embedding, 
                        payload=payload
                    ))
                    break 
                except Exception as e:
                    if attempt < retries - 1:
                        time.sleep(1)
                    else:
                        print(f"\n Skipped chunk {chunk_idx}. Error detail: {e}")

        print()
        if points:
            print("  -> Uploading new points to Qdrant...")
            client.upsert(collection_name=collection_name, points=points)
            print(f"  -> Successfully indexed: {pdf_name}\n")
            
    print("Ingestion pass completed!\n" + "="*40 + "\n")