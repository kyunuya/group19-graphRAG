from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import os


class Neo4jVectorStore:
    def __init__(self, collection_name: str = "document_chunks",
                 uri: str = None,
                 user: str = None,
                 password: str = None,
                 database: str = "neo4j",
                 embedding_model: str = "all-MiniLM-L6-v2"):
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dimension = self.embedding_model.get_sentence_embedding_dimension()
        
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "password")
        self.database = database
        
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            print(f"Connected to Neo4j at {self.uri}")
            self._create_vector_index()
        except Exception as e:
            print(f"Warning: Could not connect to Neo4j: {e}")
            print("Make sure Neo4j is running. You can start it with:")
            print("docker run -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:latest")
            self.driver = None
    
    def _create_vector_index(self):
        """Create vector index for similarity search."""
        if not self.driver:
            return
            
        with self.driver.session(database=self.database) as session:
            result = session.run("""
                SHOW INDEXES
                YIELD name, type
                WHERE name = $index_name
                RETURN count(*) as count
            """, index_name=f"{self.collection_name}_vector_index")
            
            exists = result.single()['count'] > 0
            
            if not exists:
                try:
                    session.run(f"""
                        CREATE VECTOR INDEX {self.collection_name}_vector_index IF NOT EXISTS
                        FOR (d:Document)
                        ON d.embedding
                        OPTIONS {{
                            indexConfig: {{
                                `vector.dimensions`: {self.embedding_dimension},
                                `vector.similarity_function`: 'cosine'
                            }}
                        }}
                    """)
                    print(f"Created vector index: {self.collection_name}_vector_index")
                except Exception as e:
                    print(f"Warning: Could not create vector index: {e}")
                    print("Vector search may not be available. Ensure Neo4j version >= 5.11")
            
            session.run("""
                CREATE INDEX document_id_index IF NOT EXISTS
                FOR (d:Document) ON (d.id)
            """)
    
    def close(self):
        if self.driver:
            self.driver.close()
    
    def add_documents(self, documents: List[Dict[str, any]], batch_size: int = 32):
        if not documents or not self.driver:
            return
        
        ids = []
        texts = []
        metadatas = []
        
        for doc in documents:
            ids.append(doc['id'])
            texts.append(doc['text'])
            metadatas.append(doc.get('metadata', {}))
        
        embeddings = self._embed_texts(texts, batch_size)
        
        with self.driver.session(database=self.database) as session:
            for doc_id, text, embedding, metadata in zip(ids, texts, embeddings, metadatas):
                flattened_metadata = {}
                for key, value in metadata.items():
                    if isinstance(value, (str, int, float, bool)):
                        flattened_metadata[f"meta_{key}"] = value
                    elif isinstance(value, list) and all(isinstance(v, (str, int, float, bool)) for v in value):
                        flattened_metadata[f"meta_{key}"] = value
                
                session.run("""
                    MERGE (d:Document {id: $id})
                    SET d.text = $text,
                        d.embedding = $embedding,
                        d += $metadata
                """, id=doc_id, text=text, embedding=embedding, metadata=flattened_metadata)
    
    def search(self, query: str, top_k: int = 5, 
               filter_dict: Dict = None) -> List[Dict[str, any]]:
        if not self.driver:
            return []
        
        query_embedding = self._embed_texts([query])[0]
        
        with self.driver.session(database=self.database) as session:
            try:
                result = session.run(f"""
                    CALL db.index.vector.queryNodes(
                        '{self.collection_name}_vector_index',
                        $top_k,
                        $query_embedding
                    )
                    YIELD node, score
                    RETURN node.id as id, 
                           node.text as text,
                           properties(node) as props,
                           score
                    ORDER BY score DESC
                """, top_k=top_k, query_embedding=query_embedding)
                
                formatted_results = []
                for record in result:
                    metadata = {}
                    props = record['props']
                    for key, value in props.items():
                        if key.startswith('meta_'):
                            metadata[key[5:]] = value
                    
                    formatted_results.append({
                        'id': record['id'],
                        'text': record['text'],
                        'metadata': metadata,
                        'score': float(record['score'])
                    })
                
                return formatted_results
                
            except Exception as e:
                print(f"Vector search error: {e}")
                print("Falling back to full scan (slower)")
                
                result = session.run("""
                    MATCH (d:Document)
                    WHERE d.embedding IS NOT NULL
                    RETURN d.id as id,
                           d.text as text,
                           properties(d) as props,
                           d.embedding as embedding
                """)
                
                docs_with_scores = []
                for record in result:
                    metadata = {}
                    props = record['props']
                    for key, value in props.items():
                        if key.startswith('meta_'):
                            metadata[key[5:]] = value
                    
                    doc_embedding = record['embedding']
                    similarity = self._cosine_similarity(query_embedding, doc_embedding)
                    docs_with_scores.append({
                        'id': record['id'],
                        'text': record['text'],
                        'metadata': metadata,
                        'score': similarity
                    })
                
                docs_with_scores.sort(key=lambda x: x['score'], reverse=True)
                return docs_with_scores[:top_k]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        import math
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(b * b for b in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def _embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return embeddings.tolist()
    
    def get_collection_size(self) -> int:
        if not self.driver:
            return 0
            
        with self.driver.session(database=self.database) as session:
            result = session.run("MATCH (d:Document) RETURN count(d) as count")
            return result.single()['count']
    
    def get_by_id(self, doc_id: str) -> Dict[str, any]:
        if not self.driver:
            return None
            
        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (d:Document {id: $doc_id})
                RETURN d.id as id,
                       d.text as text,
                       properties(d) as props
            """, doc_id=doc_id)
            
            record = result.single()
            if record:
                metadata = {}
                props = record['props']
                for key, value in props.items():
                    if key.startswith('meta_'):
                        metadata[key[5:]] = value
                
                return {
                    'id': record['id'],
                    'text': record['text'],
                    'metadata': metadata,
                    'score': 0.0
                }
            return None
    
    def get_by_ids_batch(self, doc_ids: List[str]) -> Dict[str, Dict[str, any]]:
        if not self.driver or not doc_ids:
            return {}
        
        with self.driver.session(database=self.database) as session:
            result = session.run("""
                MATCH (d:Document)
                WHERE d.id IN $doc_ids
                RETURN d.id as id,
                       d.text as text,
                       properties(d) as props
            """, doc_ids=list(doc_ids))
            
            documents = {}
            for record in result:
                metadata = {}
                props = record['props']
                for key, value in props.items():
                    if key.startswith('meta_'):
                        metadata[key[5:]] = value
                
                doc = {
                    'id': record['id'],
                    'text': record['text'],
                    'metadata': metadata,
                    'score': 0.0
                }
                documents[record['id']] = doc
            
            return documents
    
    def clear(self):
        """Clear all documents from collection."""
        if not self.driver:
            return
            
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (d:Document) DETACH DELETE d")
