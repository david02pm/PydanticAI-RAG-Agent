import sys
from qdrant_client import QdrantClient
from ingestion import ingest_pdfs
from Pydantic_Agent import agent 

client = QdrantClient(url="http://localhost:6333")
COLLECTION_NAME = "Your_Collection_Name"  
EMBEDDING_MODEL = "Your_Embedding_Model"
PDF_FOLDER = "documents"

def main():
    ingest_pdfs(client, COLLECTION_NAME, EMBEDDING_MODEL, PDF_FOLDER)

    prompt = input("\nEnter your question: ")
    if not prompt.strip():
        return
    
    ai_response = agent.run_sync(prompt)

    called_tools = []
    for msg in ai_response.new_messages():
        if hasattr(msg, 'parts'):
            for part in msg.parts:
                if part.part_kind == 'tool-call':
                    called_tools.append(part.tool_name)

    if called_tools:
        print(f"\n Tool used: {', '.join(called_tools)}")
    else:
        print("\nAnswering without using tools")

    
    print(f"\nAgent response:\n{ai_response}")

if __name__ == "__main__":
    main()