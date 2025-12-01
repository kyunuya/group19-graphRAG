import argparse
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.baseline_rag.rag_system import BaselineRAG
from src.utils.config import load_config, get_project_root


def load_processed_chunks(chunks_path: str):
    with open(chunks_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Run baseline RAG system")
    parser.add_argument('--query', type=str, required=True,
                       help='Query to answer')
    parser.add_argument('--chunks', type=str, default='data/processed/processed_chunks.json',
                       help='Path to processed chunks')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Configuration file path')
    parser.add_argument('--top-k', type=int, default=None,
                       help='Number of documents to retrieve')
    parser.add_argument('--index', action='store_true',
                       help='Re-index documents before querying')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    project_root = get_project_root()
    
    print("Initializing baseline RAG system...")
    rag = BaselineRAG(config)
    
    if args.index or rag.vector_store.get_collection_size() == 0:
        chunks_path = project_root / args.chunks
        print(f"Loading chunks from {chunks_path}...")
        chunks = load_processed_chunks(str(chunks_path))
        rag.index_documents(chunks)
    
    print(f"\nQuery: {args.query}")
    print("=" * 80)
    
    result = rag.query(args.query, top_k=args.top_k, return_sources=True)
    
    print(f"\nAnswer:\n{result['answer']}")
    print("\n" + "=" * 80)
    print(f"\nRetrieved {result['num_retrieved']} documents")
    
    if 'sources' in result:
        print("\nTop Sources:")
        for i, source in enumerate(result['sources'][:3], 1):
            print(f"\n{i}. [Score: {source['score']:.3f}]")
            print(f"   {source['text']}")
            print(f"   Source: {source['metadata'].get('source', 'unknown')}")


if __name__ == "__main__":
    main()
