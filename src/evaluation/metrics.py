from typing import List, Dict
import time
from bert_score import score as bert_score
from rouge_score import rouge_scorer
import re


class RAGEvaluator:

    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )

    def evaluate_answer_quality(self, generated: str, reference: str) -> Dict[str, float]:
        metrics = {}

        rouge_scores = self.rouge_scorer.score(reference, generated)
        metrics['rouge1_f'] = rouge_scores['rouge1'].fmeasure
        metrics['rouge2_f'] = rouge_scores['rouge2'].fmeasure
        metrics['rougeL_f'] = rouge_scores['rougeL'].fmeasure

        try:
            P, R, F1 = bert_score([generated], [reference], lang='en', verbose=False)
            metrics['bert_score_f1'] = F1.item()
        except Exception as e:
            print(f"BERTScore error: {e}")
            metrics['bert_score_f1'] = 0.0

        gen_normalized = self._normalize_text(generated)
        ref_normalized = self._normalize_text(reference)
        metrics['exact_match'] = 1.0 if gen_normalized == ref_normalized else 0.0

        metrics['contains_answer'] = 1.0 if ref_normalized in gen_normalized else 0.0

        return metrics

    def evaluate_retrieval_quality(self, retrieved_docs: List[Dict],
                                   relevant_doc_ids: List[str]) -> Dict[str, float]:
        retrieved_ids = [doc['id'] for doc in retrieved_docs]
        relevant_set = set(relevant_doc_ids)
        retrieved_set = set(retrieved_ids)

        true_positives = len(relevant_set & retrieved_set)
        precision = true_positives / len(retrieved_set) if retrieved_set else 0.0
        recall = true_positives / len(relevant_set) if relevant_set else 0.0

        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        mrr = 0.0
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in relevant_set:
                mrr = 1.0 / (i + 1)
                break

        metrics = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'mrr': mrr
        }

        for k in [1, 3, 5]:
            if k <= len(retrieved_ids):
                top_k_ids = set(retrieved_ids[:k])
                p_at_k = len(relevant_set & top_k_ids) / k
                metrics[f'precision@{k}'] = p_at_k

        return metrics

    def evaluate_factual_grounding(self, answer: str,
                                   retrieved_docs: List[Dict]) -> float:
        answer_sentences = self._extract_sentences(answer)

        grounded_sentences = 0
        for sentence in answer_sentences:
            sentence_normalized = self._normalize_text(sentence)

            for doc in retrieved_docs:
                doc_text_normalized = self._normalize_text(doc['text'])

                sentence_words = set(sentence_normalized.split())
                doc_words = set(doc_text_normalized.split())

                if len(sentence_words) > 0:
                    overlap = len(sentence_words & doc_words) / len(sentence_words)
                    if overlap > 0.5:
                        grounded_sentences += 1
                        break

        grounding_score = grounded_sentences / len(answer_sentences) if answer_sentences else 0.0
        return grounding_score

    def evaluate_context_quality(self, retrieved_docs: List[Dict]) -> Dict[str, float]:
        if not retrieved_docs:
            return {'avg_score': 0.0, 'score_variance': 0.0}

        scores = [doc.get('score', 0.0) for doc in retrieved_docs]

        avg_score = sum(scores) / len(scores)
        variance = sum((s - avg_score) ** 2 for s in scores) / len(scores)

        return {
            'avg_score': avg_score,
            'score_variance': variance,
            'num_docs': len(retrieved_docs)
        }

    def evaluate_multi_hop_reasoning(self, answer: str, retrieved_docs: List[Dict]) -> Dict[str, float]:
        unique_doc_ids = set(doc.get('id', '') for doc in retrieved_docs if doc.get('id'))

        answer_sentences = self._extract_sentences(answer)

        synthesis_indicators = [
            'based on', 'according to', 'requires', 'depends on',
            'relationship between', 'combined with', 'along with',
            'in addition to', 'together with', 'related to'
        ]

        synthesis_count = 0
        for sentence in answer_sentences:
            sentence_lower = sentence.lower()
            if any(indicator in sentence_lower for indicator in synthesis_indicators):
                synthesis_count += 1

        synthesis_ratio = synthesis_count / len(answer_sentences) if answer_sentences else 0.0

        answer_length = len(answer.split())

        return {
            'unique_docs_used': len(unique_doc_ids),
            'synthesis_ratio': synthesis_ratio,
            'answer_length': answer_length,
            'avg_sentences_per_doc': len(answer_sentences) / max(len(unique_doc_ids), 1)
        }

    def _normalize_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def _extract_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def measure_response_time(self, func, *args, **kwargs) -> tuple:
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()

        return result, end_time - start_time
