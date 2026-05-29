import json
import requests
import nomic
import numpy as np
from nomic import atlas
from qdrant_client import QdrantClient
from retrieval import get_all_chunks_from_qdrant

URL_QDRANT = "http://localhost:6333"
COLLECTION_NAME = "Your_Collection_Name"  
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "Your_Local_Model"  

def generate_questions_from_chunk(text_content: str) -> list:
    """Invoca a Ollama localmente de forma segura para extraer preguntas."""
    clean_text = text_content.replace("\n", " ").strip()
    
    prompt = (
        f"Based strictly on the following text, generate exactly 1 distinct question in English. "
        f"Do not include numbers, introductions, or bullet points. Return ONLY the questions, one per line.\n\n"
        f"Text: {clean_text}\n\n"
        f"Questions:"
    )
    
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3
        }
    }
    
    try:
        res = requests.post(OLLAMA_URL, json=payload, timeout=45) 
        res.raise_for_status()
        
        response_json = res.json()
        response_text = response_json.get("response", "").strip()
        
        questions = []
        for line in response_text.split("\n"):
            line = line.strip()
            if line.startswith(("-", "*", "1.", "2.")):
                line = line.lstrip("-*12. ").strip()
            if line:
                questions.append(line)
                
        return questions
        
    except Exception as e:
        print(f"Failed to generate questions for a chunk: {e}")
        return []

def main():
    nomic.login(token="Your_Login")
    client = QdrantClient(url=URL_QDRANT)
    print("Fetching all data points from Qdrant...")
    corpus_points = get_all_chunks_from_qdrant(client, COLLECTION_NAME)
    
    if not corpus_points:
        print("No elements found in the Qdrant database.")
        return

    embeddings_matrix = []
    metadata_list = []
    generated_qa_dataset = []
    
    question_counter = 1

    print(f"Extracted {len(corpus_points)} chunks. Starting dual processing pipeline...\n")

    for index, pt in enumerate(corpus_points):
        content = pt.payload.get("content", "")
        source = pt.payload.get("source_file", "Unknown")
        
        embeddings_matrix.append(pt.vector)
        metadata_list.append({
            "id": pt.id,
            "source_file": source,
            "content": content
        })
        
        print(f"[{index + 1}/{len(corpus_points)}] Generating questions for chunk from {source}...")
        questions = generate_questions_from_chunk(content)
        
        for question in questions:
            generated_qa_dataset.append({
                "id": f"Q{question_counter}",
                "query": question,
                "associated_chunk_id": pt.id
            })
            question_counter += 1

    print("\nUploading vectors and metadata matrix to Nomic Atlas...")
    
    clean_embeddings = []
    for v in embeddings_matrix:
        if isinstance(v, dict):
            clean_embeddings.append(list(v.values())[0])
        else:
            clean_embeddings.append(v)
            
    embeddings_matrix_2d = np.array(clean_embeddings, dtype=np.float32)
    print(f"Matrix shape configured for Nomic: {embeddings_matrix_2d.shape}")

    output_filename = "generated_queries_test.json"
    print(f"Saving {len(generated_qa_dataset)} generated questions to '{output_filename}'...")
    
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(generated_qa_dataset, f, indent=4, ensure_ascii=False)
    
    dataset = atlas.map_data(
        embeddings=embeddings_matrix_2d,
        data=metadata_list,
        id_field='id',
    )
    
        
    print("Pipeline finished successfully. You now have your map and your evaluation dataset ready.")

if __name__ == "__main__":
    main()