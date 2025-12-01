from tqdm import tqdm
from src.utils.text_processing import chunk_text, clean_text
from src.utils.document_loader import DocumentLoader
from src.utils.config import load_config, get_project_root, ensure_directory
import argparse
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))


def prepare_documents(input_path: str, output_path: str, config: dict):
    print(f"Loading documents from {input_path}...")
    loader = DocumentLoader()
    documents = loader.load_documents(input_path)
    print(f"Loaded {len(documents)} documents")

    doc_config = config.get('document_processing', {})
    chunk_size = doc_config.get('chunk_size', 512)
    chunk_overlap = doc_config.get('chunk_overlap', 50)
    min_chunk_size = doc_config.get('min_chunk_size', 100)

    all_chunks = []
    chunk_id = 0

    for doc_idx, doc in enumerate(tqdm(documents, desc="Processing documents")):
        content = doc['content']

        cleaned_content = clean_text(content)

        chunks = chunk_text(cleaned_content, chunk_size, chunk_overlap)

        for chunk in chunks:
            if len(chunk['text']) >= min_chunk_size:
                all_chunks.append({
                    'id': f"chunk_{chunk_id}",
                    'text': chunk['text'],
                    'metadata': {
                        'doc_id': f"doc_{doc_idx}",
                        'source': doc['metadata'].get('source', 'unknown'),
                        'chunk_index': chunk['start_idx'],
                        'token_count': chunk.get('token_count', 0)
                    }
                })
                chunk_id += 1

    print(f"Created {len(all_chunks)} chunks")

    output_file = Path(output_path) / 'processed_chunks.json'
    ensure_directory(Path(output_path))

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"Saved processed chunks to {output_file}")

    doc_metadata = [
        {
            'doc_id': f"doc_{idx}",
            'source': doc['metadata'].get('source', 'unknown'),
            'format': doc['metadata'].get('format', 'unknown'),
            'num_chars': len(doc['content'])
        }
        for idx, doc in enumerate(documents)
    ]

    metadata_file = Path(output_path) / 'document_metadata.json'
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(doc_metadata, f, indent=2)

    print(f"Saved document metadata to {metadata_file}")


def main():
    parser = argparse.ArgumentParser(description="Prepare documents for RAG system")
    parser.add_argument('--input', type=str, default='data/raw',
                        help='Input directory with raw documents')
    parser.add_argument('--output', type=str, default='data/processed',
                        help='Output directory for processed documents')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='Configuration file path')

    args = parser.parse_args()

    config = load_config(args.config)

    project_root = get_project_root()
    input_path = project_root / args.input
    output_path = project_root / args.output

    prepare_documents(str(input_path), str(output_path), config)


if __name__ == "__main__":
    main()
