from src.knowledge_graph.graph import KnowledgeGraph
from src.knowledge_graph.relation_extractor import RelationExtractor
from src.knowledge_graph.ner_extractor import NERExtractor
from src.utils.text_processing import chunk_text
from src.utils.document_loader import DocumentLoader
from src.utils.config import load_config, get_project_root
import argparse
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))


def build_knowledge_graph(input_path: str, config: dict) -> KnowledgeGraph:
    print("Loading documents...")
    loader = DocumentLoader()
    documents = loader.load_documents(input_path)
    print(f"Loaded {len(documents)} documents")

    print("Initializing NER extractor...")
    ner_config = config.get('ner', {})
    ner_extractor = NERExtractor(
        model_name=ner_config.get('spacy_model', 'en_core_web_lg'),
        entity_types=ner_config.get('entity_types'),
        min_confidence=ner_config.get('min_confidence', 0.5)
    )

    print("Initializing relation extractor...")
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

    for doc_idx, doc in enumerate(tqdm(documents, desc="Processing documents")):
        doc_id = f"doc_{doc_idx}"
        content = doc['content']

        entities = ner_extractor.extract_entities(content)

        for entity in entities:
            kg.add_entity(
                entity_text=entity['text'],
                entity_type=entity['label'],
                doc_id=doc_id,
                metadata={
                    'source': doc['metadata'].get('source', 'unknown'),
                    'confidence': entity.get('confidence', 1.0)
                }
            )

        entity_pairs = ner_extractor.extract_entity_pairs(
            content,
            max_distance=config.get('relation_extraction', {}).get('max_distance', 3)
        )

        if config.get('relation_extraction', {}).get('enabled', True):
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
    parser = argparse.ArgumentParser(description="Build knowledge graph from documents")
    parser.add_argument('--input', type=str, default='data/processed',
                        help='Input directory containing documents')
    parser.add_argument('--output', type=str, default='data/graphs/knowledge_graph.pkl',
                        help='Output path for knowledge graph')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='Configuration file path')

    args = parser.parse_args()

    config = load_config(args.config)

    project_root = get_project_root()
    input_path = project_root / args.input

    kg = build_knowledge_graph(str(input_path), config)

    output_path = project_root / args.output
    kg.save(str(output_path))
    print(f"\nKnowledge graph saved to: {output_path}")


if __name__ == "__main__":
    main()
