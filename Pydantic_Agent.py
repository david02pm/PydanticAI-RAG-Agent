import os
import re
from pydantic import BaseModel, Field 
from pydantic_ai import Agent
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.providers.ollama import OllamaProvider 
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from pypdf import PdfReader
from retrieval import hybrid_search, get_all_chunks_from_qdrant, tokenize

COLLECTION_NAME = "Your_Collection_Name"  
EMBEDDING_MODEL = "Your_Embedding_Model"
RERANK_METHOD = "cohere"  # Options: "cohere" or "math"
PDF_FOLDER = "./documents"

available_docs = []
if os.path.exists(PDF_FOLDER):
    available_docs = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith('.pdf')]

docs_list_str = "\n".join([f"- {doc}" for doc in available_docs])

client = QdrantClient(url="http://localhost:6333") 
corpus_points = get_all_chunks_from_qdrant(client, collection_name=COLLECTION_NAME)
tokenized_corpus = [tokenize(pt.payload.get("content", "")) for pt in corpus_points]
bm25_index = BM25Okapi(tokenized_corpus)

model = OllamaModel(
    model_name='qwen2.5:7b', 
    provider=OllamaProvider(base_url='http://localhost:11434/v1')
)

class WordCountSchema(BaseModel):
    chosen_filename: str = Field(
        description="The exact filename of the PDF from the available list that matches the user's natural language request. Never leave empty if a document is mentioned."
    )
    target_word: str = Field(
        default=None,
        description="Optional. A specific word to search and count occurrences of. Leave as None if the user wants a total word count."
    )

agent = Agent(
    model=model,
    system_prompt=(
        "You are an intelligent assistant with access to dynamic tools.\n\n"
        "YOU HAVE ACCESS TO THESE LOCAL PDF FILES:\n"
        f"{docs_list_str}\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. Analyze the user request. If they refer to a document using natural language (e.g., 'the cake recipe'), "
        "match it to the closest real filename from the list above and map it to the 'chosen_filename' parameter.\n"
        "2. Use 'word_count' if asked to count total words or a specific word repetition inside a file.\n"
        "3. Use 'rag_search' ONLY if you need to fetch specific facts or internal context to answer analytical questions.\n"
        "4. Use 'get_weather' if the user asks about current weather conditions.\n"
        "5. If it is a general knowledge question, respond directly using your own weights."
    )
)

@agent.tool_plain
def rag_search(query: str) -> str:
    matched_points = hybrid_search(
        prompt=query,
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_model=EMBEDDING_MODEL,
        bm25_index=bm25_index,
        corpus_points=corpus_points,
        rerank_method=RERANK_METHOD
    )
    
    if not matched_points:
        return "No relevant internal documents were found for this query."
        
    formatted_docs = []
    for point in matched_points:
        content = point.payload.get("content", "[No Content Field]")
        method = point.payload.get("retrieval_method", "Unknown")
        score = point.payload.get("hybrid_score", 0.0)
        
        formatted_docs.append(
            f"--- Document Entry ---\n"
            f"Strategy Match: {method} (Score: {score})\n"
            f"Context:\n{content}"
        )
        
    return "\n\n".join(formatted_docs)

@agent.tool_plain
def word_count(args: WordCountSchema) -> str:
    """Counts total words or target word repetitions inside a local PDF file."""
    final_text = ""
    filename = args.chosen_filename
    target_word = args.target_word
    pdf_folder = "./documents"

    if filename:
        pdf_path = os.path.join(pdf_folder, filename.strip())
        
        if os.path.exists(pdf_path):
            try:
                reader = PdfReader(pdf_path)
                extracted_text = []
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        extracted_text.append(page_text)
                final_text = " ".join(extracted_text)
            except Exception as e:
                return f"Error reading local PDF file: {e}"
        else:
            return f"Error: The model selected '{filename}', but it does not exist on disk."
    else:
        return "Error: No file was selected or mapped by the agent."

    words_list = re.findall(r'\b\w+\b', final_text.lower())
    total_words = len(words_list)

    if target_word:
        clean_target = target_word.strip().lower()
        word_occurrences = words_list.count(clean_target)
        return (
            f"The document '{filename}' contains a total of {total_words} words. "
            f"The specific word '{target_word}' is repeated {word_occurrences} times."
        )
    
    return f"The document '{filename}' contains a total of {total_words} words."

@agent.tool_plain
def get_weather() -> str:
    return f"The current weather is 22°C and with clear sky."