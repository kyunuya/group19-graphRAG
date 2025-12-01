from src.utils.config import load_config, get_project_root
from src.knowledge_graph.graph import KnowledgeGraph
from src.knowledge_graph.relation_extractor import RelationExtractor
from src.knowledge_graph.ner_extractor import NERExtractor
from src.graph_rag.graph_rag_system import GraphRAG
from src.baseline_rag.rag_system import BaselineRAG
import argparse
import json
from pathlib import Path
import sys
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))


def chunk_documents(documents, chunk_size=512, chunk_overlap=50):
    chunks = []
    chunk_id = 0

    for doc in documents:
        text = doc['text']
        doc_id = doc['id']

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            if end < len(text):
                last_period = chunk_text.rfind('.')
                last_newline = chunk_text.rfind('\n')
                break_point = max(last_period, last_newline)

                if break_point > chunk_size // 2:
                    end = start + break_point + 1
                    chunk_text = text[start:end]

            if len(chunk_text.strip()) > 50:
                chunks.append({
                    'id': f"chunk_{chunk_id}",
                    'text': chunk_text.strip(),
                    'metadata': {
                        'doc_id': doc_id,
                        'source': doc['metadata'].get('source', 'tech-qa'),
                        'chunk_index': start
                    }
                })
                chunk_id += 1

            start = end - chunk_overlap

    return chunks


def build_knowledge_graph_from_docs(documents, config):
    print("\nInitializing NER and relation extraction...")
    ner_config = config.get('ner', {})
    ner_extractor = NERExtractor(
        model_name=ner_config.get('spacy_model', 'en_core_web_lg'),
        entity_types=ner_config.get('entity_types'),
        min_confidence=ner_config.get('min_confidence', 0.5)
    )

    relation_extractor = RelationExtractor(
        model_name=ner_config.get('spacy_model', 'en_core_web_lg')
    )

    print("Building knowledge graph...")
    neo4j_config = config.get('neo4j', {})
    kg = KnowledgeGraph(
        uri=neo4j_config.get('uri'),
        user=neo4j_config.get('user'),
        password=neo4j_config.get('password'),
        database=neo4j_config.get('database', 'neo4j')
    )

    if not kg.driver:
        print("Warning: Could not connect to Neo4j. Skipping graph construction.")
        return kg

    for doc in tqdm(documents, desc="Extracting entities and relations"):
        doc_id = doc['id']
        content = doc['text']

        entities = ner_extractor.extract_entities(content)

        for entity in entities:
            kg.add_entity(
                entity_text=entity['text'],
                entity_type=entity['label'],
                doc_id=doc_id,
                metadata={
                    'source': doc['metadata'].get('source', 'tech-qa'),
                    'confidence': entity.get('confidence', 1.0)
                }
            )

        if config.get('relation_extraction', {}).get('enabled', True):
            entity_pairs = ner_extractor.extract_entity_pairs(
                content,
                max_distance=config.get('relation_extraction', {}).get('max_distance', 3)
            )

            relations = relation_extractor.extract_all_relations(content, entity_pairs)

            for relation in relations:
                kg.add_relation(
                    subject=relation['subject'],
                    predicate=relation['predicate'],
                    obj=relation['object'],
                    confidence=relation.get('confidence', 1.0),
                    metadata={
                        'doc_id': doc_id,
                        'method': relation.get('method', 'pattern_matching')
                    }
                )

    stats = kg.get_statistics()
    print("\n=== Knowledge Graph Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value}")

    return kg


def main():
    parser = argparse.ArgumentParser(
        description="Process tech-qa dataset for RAG systems"
    )
    parser.add_argument('--data-dir', type=str, default='data/tech_qa',
                        help='Directory containing tech-qa dataset')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='Configuration file path')
    parser.add_argument('--skip-graph', action='store_true',
                        help='Skip knowledge graph construction')
    parser.add_argument('--skip-index', action='store_true',
                        help='Skip document indexing')

    args = parser.parse_args()

    project_root = get_project_root()
    data_dir = project_root / args.data_dir

    config = load_config(args.config)

    train_jsonl_path = data_dir / 'train.jsonl'
    if not train_jsonl_path.exists():
        print(f"Error: Training data not found at {train_jsonl_path}")
        print("Please run: python src/download_hf_dataset.py")
        sys.exit(1)

    print("=" * 80)
    print("Processing tech-qa dataset")
    print("=" * 80)

    print(f"\nLoading documents from {train_jsonl_path}...")
    documents = []
    seen_docs = set()

    with open(train_jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            doc_text = item.get('document', '').strip()

            if doc_text and doc_text not in seen_docs:
                documents.append({
                    'id': item.get('id', f"doc_{len(documents)}"),
                    'text': doc_text,
                    'metadata': {
                        'source': 'tech-qa',
                        'original_id': item.get('id', '')
                    }
                })
                seen_docs.add(doc_text)

    print(f"Loaded {len(documents)} unique documents from training set")

    print("\nChunking documents...")
    doc_config = config.get('document_processing', {})
    chunks = chunk_documents(
        documents,
        chunk_size=doc_config.get('chunk_size', 512),
        chunk_overlap=doc_config.get('chunk_overlap', 50)
    )
    print(f"Created {len(chunks)} chunks")

    chunks_path = data_dir / 'train_chunks.json'
    with open(chunks_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"✓ Saved chunks to {chunks_path}")

    if not args.skip_graph:
        print("\n" + "=" * 80)
        print("Building Knowledge Graph")
        print("=" * 80)

        kg = build_knowledge_graph_from_docs(documents, config)

        if kg.driver:
            print("✓ Knowledge graph built successfully")
            kg.close()
        else:
            print("⚠ Knowledge graph construction skipped (Neo4j not available)")

    if not args.skip_index:
        print("\n" + "=" * 80)
        print("Indexing Documents")
        print("=" * 80)

        print("\n1. Indexing in Baseline RAG system...")
        try:
            baseline_rag = BaselineRAG(config)
            baseline_rag.index_documents(chunks)
            print(f"✓ Indexed {baseline_rag.vector_store.get_collection_size()} chunks")
        except Exception as e:
            print(f"✗ Error indexing in Baseline RAG: {e}")

        print("\n2. Indexing in GraphRAG system...")
        try:
            graphrag = GraphRAG(config=config)
            graphrag.index_documents(chunks)
            print(f"✓ Indexed {graphrag.vector_store.get_collection_size()} chunks")
        except Exception as e:
            print(f"✗ Error indexing in GraphRAG: {e}")

    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"\n✓ Processed {len(documents)} documents")
    print(f"✓ Created {len(chunks)} chunks")

    if not args.skip_graph:
        print("✓ Built knowledge graph")

    if not args.skip_index:
        print("✓ Indexed documents in vector stores")

    print("\n" + "=" * 80)
    print("Next steps:")
    print("=" * 80)
    print("\n1. Test queries:")
    print("   python src/baseline_rag/run.py --query 'What is...'")
    print("   python src/graph_rag/run.py --query 'What is...'")
    print("\n2. Run evaluation:")
    print(f"   python src/evaluation/evaluate.py --benchmark {data_dir / 'test_qa.json'}")
    print("\n3. View knowledge graph:")
    print("   Open Neo4j Browser: http://localhost:7474")
    print("   Or your AuraDB instance")


if __name__ == "__main__":
    main()
