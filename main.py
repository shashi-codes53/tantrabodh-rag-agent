import json
import sys
from agent import app

def run_query(query: str):
    initial_state = {
        "question": query,
        "retry_count": 0,
        "warnings": []
    }
    
    print(f"\n--- Processing Query: '{query}' ---")
    output = app.invoke(initial_state)
    
    final_json = json.dumps(output["final_output"], indent=2)
    print("\n--- Final Agent Response ---")
    print(final_json)
    return final_json

if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = "Can a read-only Viewer create API credentials?"
    
    run_query(query)