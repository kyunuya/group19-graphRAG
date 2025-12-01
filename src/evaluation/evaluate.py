import argparse
import json
from pathlib import Path
import sys
from typing import List, Dict

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.baseline_rag.rag_system import BaselineRAG
from src.graph_rag.graph_rag_system import GraphRAG
from src.evaluation.metrics import RAGEvaluator
from src.utils.config import load_config, get_project_root
from tqdm import tqdm


def load_benchmark(benchmark_path: str) -> List[Dict]:
    with open(benchmark_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def evaluate_system(system, benchmark: List[Dict], 
                   evaluator: RAGEvaluator, system_name: str) -> Dict[str, any]:
    results = []
    
    print(f"\nEvaluating {system_name}...")
    
    for item in tqdm(benchmark):
        question = item['question']
        reference_answer = item.get('answer', '')
        relevant_docs = item.get('relevant_docs', [])
        
        result, response_time = evaluator.measure_response_time(
            system.query, question, return_sources=True
        )
        
        generated_answer = result['answer']
        retrieved_docs = result.get('retrieved_docs', [])
        
        print(f"\n{'='*80}")
        print(f"Question: {question[:100]}...")
        print(f"Generated Answer: {generated_answer[:200]}...")
        if generated_answer.startswith("Error"):
            print("⚠️  ERROR DETECTED IN ANSWER!")
        else:
            print("✅ Valid answer generated")
        print(f"{'='*80}\n")
        
        answer_metrics = {}
        if reference_answer:
            answer_metrics = evaluator.evaluate_answer_quality(
                generated_answer, reference_answer
            )
        
        retrieval_metrics = {}
        if relevant_docs:
            retrieval_metrics = evaluator.evaluate_retrieval_quality(
                retrieved_docs, relevant_docs
            )
        
        grounding_score = evaluator.evaluate_factual_grounding(
            generated_answer, retrieved_docs
        )
        
        context_metrics = evaluator.evaluate_context_quality(retrieved_docs)
        multihop_metrics = evaluator.evaluate_multi_hop_reasoning(generated_answer, retrieved_docs)
        
        item_result = {
            'question': question,
            'generated_answer': generated_answer,
            'reference_answer': reference_answer,
            'response_time': response_time,
            'grounding_score': grounding_score,
            **answer_metrics,
            **retrieval_metrics,
            **context_metrics,
            **multihop_metrics
        }
        
        results.append(item_result)
    
    aggregated = aggregate_results(results)
    aggregated['system_name'] = system_name
    aggregated['num_questions'] = len(benchmark)
    
    return {
        'aggregated': aggregated,
        'detailed': results
    }


def aggregate_results(results: List[Dict]) -> Dict[str, float]:
    """Aggregate results across all questions."""
    if not results:
        return {}
    
    metric_keys = set()
    for result in results:
        metric_keys.update([k for k, v in result.items() 
                           if isinstance(v, (int, float)) and k not in ['question', 'generated_answer', 'reference_answer']])
    
    aggregated = {}
    for key in metric_keys:
        values = [r[key] for r in results if key in r]
        if values:
            aggregated[f'avg_{key}'] = sum(values) / len(values)
            aggregated[f'min_{key}'] = min(values)
            aggregated[f'max_{key}'] = max(values)
    
    return aggregated


def compare_systems(baseline_results: Dict, graphrag_results: Dict) -> Dict:
    """Compare results between baseline and GraphRAG."""
    comparison = {
        'baseline': baseline_results['aggregated'],
        'graphrag': graphrag_results['aggregated'],
        'improvements': {}
    }
    
    baseline_agg = baseline_results['aggregated']
    graphrag_agg = graphrag_results['aggregated']
    
    for key in baseline_agg:
        if key.startswith('avg_') and key in graphrag_agg:
            baseline_val = baseline_agg[key]
            graphrag_val = graphrag_agg[key]
            
            if baseline_val != 0:
                improvement = ((graphrag_val - baseline_val) / baseline_val) * 100
                comparison['improvements'][key] = improvement
    
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG systems")
    parser.add_argument('--benchmark', type=str, required=True,
                       help='Path to benchmark dataset (JSON)')
    parser.add_argument('--chunks', type=str, default='data/processed/processed_chunks.json',
                       help='Path to processed chunks')
    parser.add_argument('--graph', type=str, default='data/graphs/knowledge_graph.pkl',
                       help='Path to knowledge graph')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Configuration file path')
    parser.add_argument('--output', type=str, default='results/evaluation_results.json',
                       help='Output path for results')
    parser.add_argument('--systems', type=str, nargs='+', 
                       default=['baseline', 'graphrag'],
                       choices=['baseline', 'graphrag'],
                       help='Systems to evaluate')
    parser.add_argument('--vector-collection', type=str, default=None,
                       help='Custom vector store collection name (default: use config)')
    parser.add_argument('--max-questions', type=int, default=None,
                       help='Maximum number of questions to evaluate (default: all)')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    project_root = get_project_root()
    
    benchmark_path = project_root / args.benchmark
    print(f"Loading benchmark from {benchmark_path}...")
    benchmark = load_benchmark(str(benchmark_path))
    
    if args.max_questions and args.max_questions < len(benchmark):
        benchmark = benchmark[:args.max_questions]
        print(f"Limited to first {args.max_questions} questions")
    
    print(f"Evaluating {len(benchmark)} questions")
    
    chunks_path = project_root / args.chunks
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    evaluator = RAGEvaluator()
    
    all_results = {}
    
    if args.vector_collection:
        config['vector_db']['collection_name'] = args.vector_collection
    
    if 'baseline' in args.systems:
        print("\n" + "="*80)
        print("Initializing Baseline RAG...")
        baseline_rag = BaselineRAG(config)
        
        if baseline_rag.vector_store.get_collection_size() == 0:
            print("Indexing documents...")
            baseline_rag.index_documents(chunks)
        
        baseline_results = evaluate_system(
            baseline_rag, benchmark, evaluator, "Baseline RAG"
        )
        all_results['baseline'] = baseline_results
    
    if 'graphrag' in args.systems:
        print("\n" + "="*80)
        print("Initializing GraphRAG...")
        graph_path = project_root / args.graph
        graphrag = GraphRAG(kg_path=str(graph_path), config=config)
        
        if graphrag.vector_store.get_collection_size() == 0:
            print("Indexing documents...")
            graphrag.index_documents(chunks)
        
        graphrag_results = evaluate_system(
            graphrag, benchmark, evaluator, "GraphRAG"
        )
        all_results['graphrag'] = graphrag_results
    
    if 'baseline' in all_results and 'graphrag' in all_results:
        print("\n" + "="*80)
        print("Comparing systems...")
        comparison = compare_systems(
            all_results['baseline'],
            all_results['graphrag']
        )
        all_results['comparison'] = comparison
        
        print("\n=== Performance Comparison ===")
        for metric, improvement in comparison['improvements'].items():
            print(f"{metric}: {improvement:+.2f}%")
    
    output_path = project_root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    
    print("\n" + "="*80)
    print("=== Evaluation Summary ===")
    for system_name, results in all_results.items():
        if system_name != 'comparison' and 'aggregated' in results:
            print(f"\n{results['aggregated']['system_name']}:")
            for key, value in results['aggregated'].items():
                if key.startswith('avg_'):
                    print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
