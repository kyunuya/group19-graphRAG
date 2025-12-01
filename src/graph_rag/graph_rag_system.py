from src.utils.config import load_config
from src.knowledge_graph.ner_extractor import NERExtractor
from src.knowledge_graph.graph import KnowledgeGraph
from src.baseline_rag.rag_system import BaselineRAG
import sys
from pathlib import Path
from typing import Dict, List, Set
from collections import defaultdict

sys.path.append(str(Path(__file__).parent.parent.parent))


class GraphRAG(BaselineRAG):
    def __init__(self, kg_path: str = None, config: Dict = None):
        super().__init__(config)

        if config is None:
            config = load_config()

        neo4j_config = config.get('neo4j', {})
        self.kg = KnowledgeGraph(
            uri=neo4j_config.get('uri'),
            user=neo4j_config.get('user'),
            password=neo4j_config.get('password'),
            database=neo4j_config.get('database', 'neo4j')
        )

        if self.kg.driver:
            print("Connected to Neo4j knowledge graph")
            stats = self.kg.get_statistics()
            print(f"Graph stats: {stats}")
        else:
            print("Warning: Could not connect to Neo4j")

        ner_config = config.get('ner', {})
        self.ner_extractor = NERExtractor(
            model_name=ner_config.get('spacy_model', 'en_core_web_lg'),
            entity_types=ner_config.get('entity_types'),
            min_confidence=ner_config.get('min_confidence', 0.5)
        )

        expansion_config = config.get('graph_expansion', {})
        self.max_depth = expansion_config.get('max_depth', 2)
        self.max_neighbors = expansion_config.get('max_neighbors', 10)
        self.neighbor_weight = expansion_config.get('neighbor_weight', 0.7)
        self.decay_factor = expansion_config.get('decay_factor', 0.5)

    def extract_query_entities(self, query: str) -> List[str]:
        entities = self.ner_extractor.extract_entities(query)
        return [ent['text'] for ent in entities]

    def expand_with_graph(self, initial_docs: List[Dict[str, any]],
                          query_entities: List[str]) -> List[Dict[str, any]]:
        doc_scores = {}
        for doc in initial_docs:
            doc_scores[doc['id']] = {
                'semantic_score': doc['score'],
                'graph_score': 0.0,
                'doc': doc
            }

        parent_doc_ids = []
        for doc in initial_docs:
            metadata = doc.get('metadata', {})
            parent_id = metadata.get('doc_id', doc['id'])
            parent_doc_ids.append(parent_id)

        print(f"  [GraphRAG] Batch fetching entities for {len(parent_doc_ids)} parent documents...")
        print(f"  [GraphRAG] Sample parent doc IDs: {parent_doc_ids[:3]}")
        initial_doc_entities_map = self.kg.get_entities_for_documents_batch(parent_doc_ids)
        doc_entities = set()
        for entities in initial_doc_entities_map.values():
            doc_entities.update(entities)
        print(f"  [GraphRAG] Found {len(doc_entities)} unique entities in initial documents")

        all_entities = set(query_entities) | doc_entities

        print(f"  [GraphRAG] Batch fetching neighbors for {len(all_entities)} entities...")
        neighbors = self.kg.get_entity_neighbors_batch(list(all_entities), self.max_depth, self.max_neighbors)
        print(f"  [GraphRAG] Found {len(neighbors)} neighboring entities")
        expanded_entities = set(all_entities) | neighbors

        print(f"  [GraphRAG] Batch fetching documents for {len(expanded_entities)} expanded entities...")
        expanded_doc_ids = self.kg.get_documents_for_entities_batch(list(expanded_entities))
        print(f"  [GraphRAG] Found {len(expanded_doc_ids)} documents containing these entities")

        new_doc_ids = [doc_id for doc_id in expanded_doc_ids if doc_id not in doc_scores]

        if new_doc_ids:
            print(f"  [GraphRAG] Batch retrieving {len(new_doc_ids)} expanded documents...")
            retrieved_docs_map = self.vector_store.get_by_ids_batch(new_doc_ids)
            print(f"  [GraphRAG] Successfully retrieved {len(retrieved_docs_map)} documents")

            print(f"  [GraphRAG] Batch fetching entities for {len(new_doc_ids)} expanded documents...")
            new_doc_entities_map = self.kg.get_entities_for_documents_batch(list(new_doc_ids))
            print(f"  [GraphRAG] Successfully fetched entities for {len(new_doc_entities_map)} documents")

            for doc_id in new_doc_ids:
                if doc_id in retrieved_docs_map:
                    doc_entities_set = new_doc_entities_map.get(doc_id, set())

                    overlap = len(doc_entities_set & all_entities)
                    total_entities = max(len(all_entities), 1)
                    normalized_overlap = overlap / total_entities
                    graph_score = normalized_overlap * self.neighbor_weight

                    doc_scores[doc_id] = {
                        'semantic_score': 0.0,
                        'graph_score': graph_score,
                        'doc': retrieved_docs_map[doc_id]
                    }

        existing_doc_ids = [doc_id for doc_id in expanded_doc_ids if doc_id in doc_scores and doc_id not in new_doc_ids]
        if existing_doc_ids:
            print(f"  [GraphRAG] Updating graph scores for {len(existing_doc_ids)} initial documents...")
            existing_doc_entities_map = self.kg.get_entities_for_documents_batch(existing_doc_ids)
            for doc_id in existing_doc_ids:
                doc_entities_set = existing_doc_entities_map.get(doc_id, set())
                overlap = len(doc_entities_set & all_entities)
                total_entities = max(len(all_entities), 1)
                normalized_overlap = overlap / total_entities
                doc_scores[doc_id]['graph_score'] = normalized_overlap * self.neighbor_weight

        return doc_scores

    def rerank_documents(self, doc_scores: Dict[str, Dict]) -> List[Dict[str, any]]:
        ranked_docs = []

        for doc_id, score_info in doc_scores.items():
            if score_info['doc'] is None:
                continue

            combined_score = (
                score_info['semantic_score'] +
                score_info['graph_score'] * self.decay_factor
            )

            doc = score_info['doc'].copy()
            doc['combined_score'] = combined_score
            doc['semantic_score'] = score_info['semantic_score']
            doc['graph_score'] = score_info['graph_score']

            ranked_docs.append(doc)

        ranked_docs.sort(key=lambda x: x['combined_score'], reverse=True)

        return ranked_docs

    def retrieve_with_graph_expansion(self, query: str,
                                      top_k: int = None) -> Dict[str, any]:
        if top_k is None:
            top_k = self.top_k

        query_entities = self.extract_query_entities(query)

        initial_top_k = min(top_k * 2, 20)
        initial_docs = self.retrieve(query, top_k=initial_top_k)

        doc_scores = self.expand_with_graph(initial_docs, query_entities)

        ranked_docs = self.rerank_documents(doc_scores)

        top_doc_ids = [doc['id'] for doc in ranked_docs[:5]]
        doc_entities_map = self.kg.get_entities_for_documents_batch(top_doc_ids)

        context_entities = set(query_entities)
        for entities in doc_entities_map.values():
            context_entities.update(entities)

        relational_context = self.kg.get_relational_context(list(context_entities))

        return {
            'docs': ranked_docs[:top_k],
            'relational_context': relational_context
        }

    def query(self, query: str, top_k: int = None,
              return_sources: bool = True) -> Dict[str, any]:
        retrieval_result = self.retrieve_with_graph_expansion(query, top_k)
        retrieved_docs = retrieval_result['docs']
        relational_context = retrieval_result['relational_context']

        context_texts = [doc['text'] for doc in retrieved_docs]

        if relational_context:
            graph_context_str = "KNOWLEDGE GRAPH FACTS:\n" + "\n".join(relational_context)
            context_texts.insert(0, graph_context_str)

        result = self.llm.generate_with_sources(query, retrieved_docs)

        full_context = []
        if relational_context:
            full_context.append("STRUCTURED KNOWLEDGE (GRAPH):\n" + "\n".join(relational_context))

        for i, doc in enumerate(retrieved_docs):
            full_context.append(f"DOCUMENT {i+1}:\n{doc['text']}")

        answer = self.llm.generate(query, full_context)

        output = {
            'answer': answer,
            'num_retrieved': len(retrieved_docs)
        }

        if return_sources:
            sources = [
                {
                    'id': doc['id'],
                    'score': doc.get('combined_score', doc.get('score', 0)),
                    'text': doc['text'][:200] + "..." if len(doc['text']) > 200 else doc['text'],
                    'metadata': doc.get('metadata', {})
                }
                for doc in retrieved_docs
            ]
            output['sources'] = sources
            output['retrieved_docs'] = retrieved_docs
            output['relational_context'] = relational_context

        return output
