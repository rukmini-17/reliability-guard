import os
import shutil
from dotenv import load_dotenv
load_dotenv()
from src.graph import build_graph

def main():
    print("SYSTEM: Reliability Guard Online (Multi-Document Mode).")
    print("Type 'exit' to shut down. Type 'reset' to rebuild the database.")
    
    app = build_graph()
    
    while True:
        query = input("\nPROMPT: Ask a question: ")
        
        if query.strip().lower() in ['exit', 'quit']:
            print("\nSYSTEM: Shutting down. Goodbye!")
            break
            
        if query.strip().lower() == 'reset':
            print("\nSYSTEM: Wiping ChromaDB...")
            if os.path.exists("./chroma_db"):
                shutil.rmtree("./chroma_db")
            print("Restart the script to ingest the new PDFs.")
            break
            
        initial_state = {"query": query, "iteration_count": 0, "faithfulness_score": 0.0}
        
        final_state = None
        for state in app.stream(initial_state, stream_mode="values"):
            final_state = state
            iters = state.get("iteration_count", 0)
            if iters > 0:
                print(f"LOG: Node execution state captured. Iterations: {iters}")

        print("\n" + "="*50)
        print("FINAL CERTIFIED ANSWER:")
        print(final_state.get("generation", "Error: No answer generated."))
        print("="*50)

if __name__ == "__main__":
    main()