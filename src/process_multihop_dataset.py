#!/usr/bin/env python3
from src.knowledge_graph.graph import KnowledgeGraph
from src.knowledge_graph.relation_extractor import RelationExtractor
from src.knowledge_graph.ner_extractor import NERExtractor
from src.utils.text_processing import chunk_text
from src.baseline_rag.neo4j_vector_store import Neo4jVectorStore
from src.utils.config import load_config
import json
import sys
from pathlib import Path
from tqdm import tqdm

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))


def process_multihop_dataset():
    print("Loading configuration...")
    config = load_config()

    data_dir = project_root / 'data' / 'multihop_qa'
    with open(data_dir / 'documents.json', 'r') as f:
        documents = json.load(f)

    print(f"Loaded {len(documents)} documents")

    print("\nChunking documents...")
    doc_config = config.get('document_processing', {})
    chunk_size = doc_config.get('chunk_size', 512)
    chunk_overlap = doc_config.get('chunk_overlap', 50)

    chunks = []
    chunk_id = 0

    for doc in tqdm(documents):
        text = doc['text']
        doc_id = doc['id']

        if len(text) < chunk_size:
            chunks.append({
                'id': f"chunk_{chunk_id}",
                'text': text,
                'metadata': {
                    'doc_id': doc_id,
                    'source': doc['metadata']['source'],
                    'chunk_index': 0
                }
            })
            chunk_id += 1
        else:
            text_chunks = chunk_text(text, chunk_size, chunk_overlap)
            for i, chunk_dict in enumerate(text_chunks):
                chunks.append({
                    'id': f"chunk_{chunk_id}",
                    'text': chunk_dict['text'],
                    'metadata': {
                        'doc_id': doc_id,
                        'source': doc['metadata']['source'],
                        'chunk_index': chunk_dict['start_idx']
                    }
                })
                chunk_id += 1

    print(f"Created {len(chunks)} chunks")

    with open(data_dir / 'chunks.json', 'w') as f:
        json.dump(chunks, f, indent=2)

    print(f"Saved chunks to {data_dir / 'chunks.json'}")

    print("\nBuilding vector store...")
    vector_store = Neo4jVectorStore(
        collection_name="multihop_qa_chunks",
        embedding_model=config['embedding']['model_name']
    )

    collection_size = vector_store.get_collection_size()
    if collection_size > 0:
        print(f"Vector store already has {collection_size} documents, skipping indexing...")
    else:
        print("Indexing documents to vector store...")
        vector_store.add_documents(chunks)
        print(f"Added {len(chunks)} chunks to vector store")

    print("\nBuilding knowledge graph...")
    ner_config = config.get('ner', {})
    ner_extractor = NERExtractor(
        model_name=ner_config.get('spacy_model', 'en_core_web_lg'),
        entity_types=ner_config.get('entity_types'),
        min_confidence=ner_config.get('min_confidence', 0.5)
    )

    relation_extractor = RelationExtractor(
        model_name=ner_config.get('spacy_model', 'en_core_web_lg')
    )

    kg = KnowledgeGraph()

    print("Extracting entities and building knowledge graph...")
    batch_size = 100

    for batch_start in tqdm(range(0, len(documents), batch_size), desc="Processing batches"):
        batch_docs = documents[batch_start:batch_start + batch_size]

        kg = KnowledgeGraph()

        for doc in batch_docs:
            doc_id = doc['id']
            text = doc['text']

            try:
                entities = ner_extractor.extract_entities(text)

                for entity in entities:
                    kg.add_entity(entity['text'], entity['label'], doc_id=doc_id)
            except Exception as e:
                print(f"\nError processing document {doc_id}: {e}")
                continue

        if kg.driver:
            kg.driver.close()

    kg = KnowledgeGraph()

    stats = kg.get_statistics()
    print("\nKnowledge Graph Statistics:")
    print(f"  Entities: {stats['num_entities']}")
    print(f"  Relations: {stats['num_relations']}")
    print(f"  Documents: {stats['num_documents']}")

    print("\n" + "=" * 80)
    print("✅ Multi-hop QA dataset processing complete!")
    print("=" * 80)
    print(f"Documents: {data_dir / 'documents.json'}")
    print(f"Chunks: {data_dir / 'chunks.json'}")
    print(f"Test questions: {data_dir / 'test_qa.json'}")
    print(f"Vector store: Neo4j collection 'multihop_qa_chunks'")
    print(f"Knowledge graph: {stats['num_entities']} entities, {stats['num_relations']} relations")


if __name__ == "__main__":
    process_multihop_dataset()
