import json
import requests
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from retrieval import get_all_chunks_from_qdrant, hybrid_search, tokenize

client = QdrantClient(url="http://localhost:6333")
COLLECTION_NAME = "Your_Collection_Name"  
EMBEDDING_MODEL = "Your_Embedding_Model"
SORTING_METHOD = "math" # can be math or cohere
INPUT_FILENAME = "generated_queries_test.json"

def run_accuracy_test():
    if not client.collection_exists(collection_name=COLLECTION_NAME):
        print(f"Error: Collection '{COLLECTION_NAME}' does not exist.")
        return

    try:
        with open(INPUT_FILENAME, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file '{INPUT_FILENAME}' was not found. Please run the generator script first.")
        return

    all_points = get_all_chunks_from_qdrant(client, COLLECTION_NAME)
    corpus_points = [p for p in all_points if p.payload.get('content')]
    tokenized_corpus = [tokenize(p.payload['content']) for p in corpus_points]
    bm25 = BM25Okapi(tokenized_corpus)
    
    print("\n=== STARTING AUTOMATED HYBRID RAG ACCURACY TEST ===")
    results_report = []
    hits = 0

    for item in dataset:


        retrieved_points = hybrid_search(
            item["query"], 
            client, 
            COLLECTION_NAME, 
            EMBEDDING_MODEL, 
            bm25, 
            corpus_points, 
            rerank_method=SORTING_METHOD
        )
        
        if not retrieved_points:
            print("No relevant information was found above the threshold.")

        retrieved_ids = []
        for idx, point in enumerate(retrieved_points, 1):
            source = point.payload.get('source_file', 'Unknown')
            content = point.payload.get('content', '').strip()
            method = point.payload.get('retrieval_method', 'Unknown')
            
            retrieved_ids.append(point.id)
                
        expected_id = item["associated_chunk_id"]
        if expected_id in retrieved_ids:
            is_hit = 1
        else:
            is_hit = 0

        hits += is_hit
        results_report.append({"id": item["id"], "query": item["query"], "hit": is_hit})

    total_questions = len(dataset)
    if total_questions == 0:
        print("Error: The test dataset is empty.")
        return

    hit_rate = (hits / total_questions) * 100

    print("\n=== FINAL TEST REPORT ===")
    print(f"Total Evaluated Queries: {total_questions}")
    print(f"Successful Retrievals (Hits): {hits}")
    print(f"RETRIEVAL HIT RATE: {hit_rate:.2f}%\n")

if __name__ == "__main__":
    run_accuracy_test()