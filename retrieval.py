import re
import requests
import cohere
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

#co = cohere.Client('Your_Cohere_API')
threshold = 0.3 #between 0.0 and 1.0

def tokenize(text: str) -> list[str]:
    """Strips punctuation, lowercases, and splits text into clean alphanumeric words."""
    return re.findall(r'\b\w+\b', text.lower())

def get_all_chunks_from_qdrant(client: QdrantClient, collection_name: str):
    """Retrieves all data points from Qdrant to build the BM25 index matrix."""
    all_points = []
    next_page = None
    while True:
        res, next_page = client.scroll(
            collection_name=collection_name,
            limit=100,
            with_payload=True,
            with_vectors=True,
            scroll_filter=None,
            offset=next_page
        )
        all_points.extend(res)
        if not next_page:
            break
    return all_points


def cohere_reranking_strategy(prompt: str, hybrid_pool: list) -> list:
    """Strategy A: Uses Cohere's Cross-Encoder API to rerank the candidates."""
    documents_text = [item["point"].payload["content"] for item in hybrid_pool]
    
    try:
        rerank_response = co.rerank(
            model="rerank-v3.5",
            query=prompt,
            documents=documents_text,
            top_n=5
        )
        
        final_top_5 = []
        for result in rerank_response.results:
            if result.relevance_score < threshold:
                continue
                
            candidate = hybrid_pool[result.index]
            point = candidate["point"]
            point.payload["retrieval_method"] = f"Cohere Rerank ({candidate['method']})"
            point.payload["hybrid_score"] = round(result.relevance_score, 4)
            final_top_5.append(point)
            
        return final_top_5

    except Exception as e:
        print(f"\nCohere API failed: {e}. Falling back to Math Strategy...")
        return custom_math_strategy(hybrid_pool)


def custom_math_strategy(hybrid_pool: list) -> list:
    """Strategy B: Uses Min-Max normalization with a +1.0 hybrid match boost."""
    final_list = []
    
    sem_scores = [item["raw_semantic_score"] for item in hybrid_pool if item["raw_semantic_score"] > 0]
    bm25_scores_pool = [item["raw_bm25_score"] for item in hybrid_pool if item["raw_bm25_score"] > 0]
    
    max_sem, min_sem = (max(sem_scores), min(sem_scores)) if sem_scores else (1.0, 0.0)
    sem_denom = (max_sem - min_sem) if max_sem != min_sem else 1.0
    
    max_bm25, min_bm25 = (max(bm25_scores_pool), min(bm25_scores_pool)) if bm25_scores_pool else (1.0, 0.0)
    bm25_denom = (max_bm25 - min_bm25) if max_bm25 != min_bm25 else 1.0


    for item in hybrid_pool:
        point = item["point"]
        
        norm_sem = (item["raw_semantic_score"] - min_sem) / sem_denom if item["raw_semantic_score"] > 0 else 0.0
        norm_bm25 = (item["raw_bm25_score"] - min_bm25) / bm25_denom if item["raw_bm25_score"] > 0 else 0.0
        
        base_score = (0.5 * norm_sem) + (0.5 * norm_bm25)
        final_score = base_score + 1.0 if item["method"] == "Hybrid (Both)" else base_score
        
        if final_score < threshold:
            continue
            
        point.payload["retrieval_method"] = item["method"]
        point.payload["hybrid_score"] = round(final_score, 4)
        
        final_list.append((point, final_score))

    final_list.sort(key=lambda x: x[1], reverse=True)
    return [item[0] for item in final_list[:5]]


def hybrid_search(prompt: str, client: QdrantClient, collection_name: str, embedding_model: str, 
                  bm25_index: BM25Okapi, corpus_points: list, rerank_method: str = "math") -> list:
    """Runs parallel queries (Top 10) and routes to the selected sorting strategy function."""
    
    search_query = f"Represent this sentence for searching relevant passages: {prompt}"
    payload_data = {"model": embedding_model, "prompt": search_query, "input": search_query}
    
    response = requests.post("http://localhost:11434/api/embeddings", json=payload_data, timeout=30)
    response.raise_for_status()
    query_embedding = response.json()["embedding"]

    semantic_results = client.query_points(
        collection_name=collection_name, query=query_embedding, with_payload=True, limit=10
    ).points

    tokenized_query = tokenize(prompt)
    bm25_scores = bm25_index.get_scores(tokenized_query)
    top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:10]

    consolidated_pool = {}

    for pt in semantic_results:
        consolidated_pool[pt.id] = {
            "point": pt, "raw_semantic_score": pt.score, "raw_bm25_score": 0.0, "method": "Semantic"
        }

    valid_bm25_indices = [idx for idx in top_bm25_indices if bm25_scores[idx] > 0]
    for idx in valid_bm25_indices:
        point = corpus_points[idx]
        if point.id in consolidated_pool:
            consolidated_pool[point.id]["raw_bm25_score"] = bm25_scores[idx]
            consolidated_pool[point.id]["method"] = "Hybrid (Both)"
        else:
            consolidated_pool[point.id] = {
                "point": point, "raw_semantic_score": 0.0, "raw_bm25_score": bm25_scores[idx], "method": "BM25"
            }

    hybrid_pool = list(consolidated_pool.values())

    if rerank_method.lower() == "cohere":
        return cohere_reranking_strategy(prompt, hybrid_pool)
    else:
        return custom_math_strategy(hybrid_pool)