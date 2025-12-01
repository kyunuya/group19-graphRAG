from neo4j import GraphDatabase
from typing import List, Dict, Set
from collections import defaultdict
import os


class KnowledgeGraph:
    def __init__(self, uri: str = None, user: str = None, password: str = None, database: str = "neo4j"):
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "password")
        self.database = database

        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            print(f"Connected to Neo4j at {self.uri}")
            self._create_indexes()
        except Exception as e:
            print(f"Warning: Could not connect to Neo4j: {e}")
            print("Make sure Neo4j is running. You can start it with: docker run -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:latest")
            self.driver = None

    def _create_indexes(self):
        if not self.driver:
            return

        with self.driver.session(database=self.database) as session:
            session.run("""
                CREATE CONSTRAINT entity_name IF NOT EXISTS
                FOR (e:Entity) REQUIRE e.name IS UNIQUE
            """)

            session.run("""
                CREATE INDEX entity_type IF NOT EXISTS
                FOR (e:Entity) ON (e.entity_type)
            """)

            session.run("""
                CREATE CONSTRAINT document_id IF NOT EXISTS
                FOR (d:Document) REQUIRE d.id IS UNIQUE
            """)

    def close(self):
        if self.driver:
            self.driver.close()

    def add_entity(self, entity_text: str, entity_type: str,
                   doc_id: str = None, metadata: Dict = None):
        if not self.driver:
            return

        with self.driver.session(database=self.database) as session:
            flat_metadata = {}
            if metadata:
                for key, value in metadata.items():
                    if isinstance(value, (str, int, float, bool)):
                        flat_metadata[f"meta_{key}"] = value
                    else:
                        flat_metadata[f"meta_{key}"] = str(value)

            session.run("""
                MERGE (e:Entity {name: $name})
                SET e.entity_type = $entity_type
            """ + "".join([f", e.{k} = ${k}" for k in flat_metadata.keys()]),
                        name=entity_text, entity_type=entity_type, **flat_metadata)

            if doc_id:
                session.run("""
                    MERGE (d:Document {id: $doc_id})
                    MERGE (e:Entity {name: $entity_text})
                    MERGE (e)-[:APPEARS_IN]->(d)
                """, doc_id=doc_id, entity_text=entity_text)

    def add_relation(self, subject: str, predicate: str, obj: str,
                     confidence: float = 1.0, metadata: Dict = None):
        if not self.driver:
            return

        with self.driver.session(database=self.database) as session:
            import re
            rel_type = predicate.upper().replace(" ", "_").replace("-", "_")
            rel_type = re.sub(r'[^A-Z0-9_]', '', rel_type)
            if rel_type and rel_type[0].isdigit():
                rel_type = 'REL_' + rel_type
            if not rel_type:
                rel_type = 'RELATED_TO'

            flat_metadata = {}
            if metadata:
                for key, value in metadata.items():
                    if isinstance(value, (str, int, float, bool)):
                        flat_metadata[f"meta_{key}"] = value
                    else:
                        flat_metadata[f"meta_{key}"] = str(value)

            query = f"""
                MERGE (s:Entity {{name: $subject}})
                MERGE (o:Entity {{name: $obj}})
                MERGE (s)-[r:{rel_type}]->(o)
                SET r.predicate = $predicate,
                    r.confidence = $confidence
            """

            for key in flat_metadata.keys():
                query += f", r.{key} = ${key}"

            session.run(query, subject=subject, obj=obj, predicate=predicate,
                        confidence=confidence, **flat_metadata)

    def get_entity_neighbors(self, entity: str, max_depth: int = 1) -> Set[str]:
        if not self.driver:
            return set()

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH path = (e:Entity {name: $entity})-[*1..""" + str(max_depth) + """]->(neighbor:Entity)
                RETURN DISTINCT neighbor.name as name
                UNION
                MATCH path = (e:Entity {name: $entity})<-[*1..""" + str(max_depth) + """]-(neighbor:Entity)
                RETURN DISTINCT neighbor.name as name
            """, entity=entity)

            neighbors = {record["name"] for record in result}
            return neighbors

    def get_entity_neighbors_batch(self, entities: List[str], max_depth: int = 1, max_per_entity: int = 10) -> Set[str]:
        if not self.driver or not entities:
            return set()

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (e:Entity)-[*1..""" + str(max_depth) + """]->(neighbor:Entity)
                WHERE e.name IN $entities
                RETURN DISTINCT neighbor.name as name
                UNION
                MATCH (e:Entity)<-[*1..""" + str(max_depth) + """]-(neighbor:Entity)
                WHERE e.name IN $entities
                RETURN DISTINCT neighbor.name as name
            """, entities=list(entities))

            neighbors = {record["name"] for record in result}
            return neighbors

    def get_entity_relations(self, entity: str) -> List[Dict[str, any]]:
        if not self.driver:
            return []

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (s:Entity {name: $entity})-[r]->(o:Entity)
                RETURN s.name as subject, r.predicate as predicate, 
                       o.name as object, r.confidence as confidence
                UNION
                MATCH (s:Entity)-[r]->(o:Entity {name: $entity})
                RETURN s.name as subject, r.predicate as predicate, 
                       o.name as object, r.confidence as confidence
            """, entity=entity)

            relations = []
            for record in result:
                relations.append({
                    'subject': record['subject'],
                    'predicate': record['predicate'],
                    'object': record['object'],
                    'confidence': record['confidence'] or 1.0
                })

            return relations

    def get_documents_for_entity(self, entity: str) -> Set[str]:
        if not self.driver:
            return set()

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (e:Entity {name: $entity})-[:APPEARS_IN]->(d:Document)
                RETURN d.id as doc_id
            """, entity=entity)

            return {record['doc_id'] for record in result}

    def get_documents_for_entities_batch(self, entities: List[str]) -> Set[str]:
        if not self.driver or not entities:
            return set()

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (e:Entity)-[:APPEARS_IN]->(d:Document)
                WHERE e.name IN $entities
                RETURN DISTINCT d.id as doc_id
            """, entities=list(entities))

            return {record['doc_id'] for record in result}

    def get_entities_for_document(self, doc_id: str) -> Set[str]:
        if not self.driver:
            return set()

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (e:Entity)-[:APPEARS_IN]->(d:Document {id: $doc_id})
                RETURN e.name as entity
            """, doc_id=doc_id)

            return {record['entity'] for record in result}

    def get_entities_for_documents_batch(self, doc_ids: List[str]) -> Dict[str, Set[str]]:
        if not self.driver or not doc_ids:
            return {}

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (e:Entity)-[:APPEARS_IN]->(d:Document)
                WHERE d.id IN $doc_ids
                RETURN d.id as doc_id, collect(DISTINCT e.name) as entities
            """, doc_ids=list(doc_ids))

            doc_entities_map = {}
            for record in result:
                doc_id = record['doc_id']
                entities = record['entities']
                doc_entities_map[doc_id] = set(entities) if entities else set()

            for doc_id in doc_ids:
                if doc_id not in doc_entities_map:
                    doc_entities_map[doc_id] = set()

            return doc_entities_map

    def get_relational_context(self, entities: List[str], max_depth: int = 2, limit: int = 20) -> List[str]:
        if not self.driver or not entities:
            return []

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (s:Entity)-[r]->(o:Entity)
                WHERE s.name IN $entities AND o.name IN $entities
                RETURN s.name as subject, type(r) as predicate, o.name as object
                LIMIT $limit
                UNION
                MATCH (s:Entity)-[r]->(o:Entity)
                WHERE s.name IN $entities AND NOT o.name IN $entities
                RETURN s.name as subject, type(r) as predicate, o.name as object
                LIMIT $limit
            """, entities=list(entities), limit=limit)

            triplets = []
            for record in result:
                triplets.append(f"{record['subject']} {record['predicate']} {record['object']}")

            return triplets[:limit]

    def get_subgraph(self, entities: List[str], max_depth: int = 1) -> Dict:
        if not self.driver:
            return {'nodes': [], 'relationships': []}

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH path = (e:Entity)-[*0..""" + str(max_depth) + """]->(n:Entity)
                WHERE e.name IN $entities
                RETURN DISTINCT e, n, relationships(path) as rels
            """, entities=entities)

            nodes = set()
            relationships = []

            for record in result:
                if record['e']:
                    nodes.add(record['e']['name'])
                if record['n']:
                    nodes.add(record['n']['name'])
                for rel in record['rels']:
                    relationships.append({
                        'start': rel.start_node['name'],
                        'type': rel.type,
                        'end': rel.end_node['name']
                    })

            return {
                'nodes': list(nodes),
                'relationships': relationships
            }

    def get_shortest_path(self, entity1: str, entity2: str) -> List[str]:
        if not self.driver:
            return []

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH path = shortestPath((e1:Entity {name: $entity1})-[*]-(e2:Entity {name: $entity2}))
                RETURN [node in nodes(path) | node.name] as path
            """, entity1=entity1, entity2=entity2)

            record = result.single()
            return record['path'] if record else []

    def has_entity(self, entity: str) -> bool:
        if not self.driver:
            return False

        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (e:Entity {name: $entity})
                RETURN count(e) > 0 as exists
            """, entity=entity)

            record = result.single()
            return record['exists'] if record else False

    def has_entity_document(self, entity: str, doc_id: str) -> bool:
        return doc_id in self.get_documents_for_entity(entity)

    def get_statistics(self) -> Dict[str, any]:
        if not self.driver:
            return {
                'num_entities': 0,
                'num_relations': 0,
                'num_documents': 0,
                'avg_degree': 0.0,
                'density': 0.0
            }

        with self.driver.session(database=self.database) as session:
            entity_result = session.run("MATCH (e:Entity) RETURN count(e) as count")
            num_entities = entity_result.single()['count']

            rel_result = session.run("MATCH ()-[r]->() RETURN count(r) as count")
            num_relations = rel_result.single()['count']

            doc_result = session.run("MATCH (d:Document) RETURN count(d) as count")
            num_documents = doc_result.single()['count']

            avg_degree = (2 * num_relations / num_entities) if num_entities > 0 else 0.0

            max_edges = num_entities * (num_entities - 1)
            density = num_relations / max_edges if max_edges > 0 else 0.0

            return {
                'num_entities': num_entities,
                'num_relations': num_relations,
                'num_documents': num_documents,
                'avg_degree': avg_degree,
                'density': density
            }

    def clear(self):
        if not self.driver:
            return

        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")

    def save(self, path: str = None):
        stats = self.get_statistics()
        print(f"Neo4j graph statistics: {stats}")
        print("Note: Data is automatically persisted in Neo4j database")

    @classmethod
    def load(cls, path: str = None, uri: str = None, user: str = None,
             password: str = None, database: str = "neo4j") -> 'KnowledgeGraph':
        return cls(uri=uri, user=user, password=password, database=database)
