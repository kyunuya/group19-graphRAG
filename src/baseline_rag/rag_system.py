from src.utils.config import load_config
from src.baseline_rag.llm_interface import LLMInterface
from src.baseline_rag.neo4j_vector_store import Neo4jVectorStore
import sys
from pathlib import Path
from typing import Dict, List

sys.path.append(str(Path(__file__).parent.parent.parent))

class BaselineRAG:
    def __init__(self, config: Dict = None):
        if config is None:
            config = load_config()

        self.config = config

        neo4j_config = config.get('neo4j', {})
        embedding_config = config.get('embeddings', {})

        self.vector_store = Neo4jVectorStore(
            uri=neo4j_config.get('uri'),
            user=neo4j_config.get('user'),
            password=neo4j_config.get('password'),
            database=neo4j_config.get('database', 'neo4j'),
            embedding_model=embedding_config.get('model_name', 'all-MiniLM-L6-v2')
        )

        llm_config = config.get('llm', {})

        provider = llm_config.get('provider', 'openai')
        if provider == 'gemini':
            gemini_config = config.get('gemini', {})
            model = gemini_config.get('model', 'gemini-2.0-flash-exp')
            rate_limit_rpm = gemini_config.get('rate_limit_rpm', 10)
        elif provider == 'ollama':
            model = config.get('ollama', {}).get('model', 'llama2')
            rate_limit_rpm = None
        else:
            model = llm_config.get('model', 'gpt-3.5-turbo')
            rate_limit_rpm = None

        self.llm = LLMInterface(
            provider=provider,
            model=model,
            temperature=llm_config.get('temperature', 0.7),
            max_tokens=llm_config.get('max_tokens', 500),
            api_key=llm_config.get('api_key'),
            rate_limit_rpm=rate_limit_rpm
        )

        self.top_k = config.get('retrieval', {}).get('top_k', 5)

    def index_documents(self, documents: List[Dict[str, any]]):
        print(f"Indexing {len(documents)} documents...")
        self.vector_store.add_documents(documents)
        print(f"Indexed {self.vector_store.get_collection_size()} documents")

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, any]]:
        if top_k is None:
            top_k = self.top_k

        results = self.vector_store.search(query, top_k=top_k)
        return results

    def generate_answer(self, query: str, retrieved_docs: List[Dict[str, any]]) -> str:
        result = self.llm.generate_with_sources(query, retrieved_docs)
        return result['answer']

    def query(self, query: str, top_k: int = None, return_sources: bool = True) -> Dict[str, any]:
        retrieved_docs = self.retrieve(query, top_k)

        result = self.llm.generate_with_sources(query, retrieved_docs)

        output = {
            'answer': result['answer'],
            'num_retrieved': len(retrieved_docs)
        }

        if return_sources:
            output['sources'] = result['sources']
            output['retrieved_docs'] = retrieved_docs

        return output
