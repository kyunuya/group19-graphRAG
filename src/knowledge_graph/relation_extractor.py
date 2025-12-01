import spacy
from typing import List, Dict, Tuple
import re


class RelationExtractor:
    def __init__(self, model_name: str = "en_core_web_lg"):
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"Model {model_name} not found. Please run: python -m spacy download {model_name}")
            raise

        self.relation_patterns = {
            'works_for': [
                r'works? (at|for)',
                r'employed by',
                r'(CEO|CTO|employee) (of|at)',
            ],
            'located_in': [
                r'located in',
                r'based in',
                r'headquarters in',
                r'office in',
            ],
            'part_of': [
                r'part of',
                r'member of',
                r'belongs to',
                r'division of',
            ],
            'created_by': [
                r'created by',
                r'founded by',
                r'developed by',
                r'invented by',
            ],
            'related_to': [
                r'related to',
                r'associated with',
                r'connected to',
            ]
        }

    def extract_relations(self, text: str,
                          entity_pairs: List[Tuple[Dict, Dict]]) -> List[Dict[str, any]]:
        doc = self.nlp(text)
        relations = []

        for ent1, ent2 in entity_pairs:
            start = min(ent1['start_token'], ent2['start_token'])
            end = max(ent1['end_token'], ent2['end_token'])

            between_tokens = doc[start:end]
            between_text = between_tokens.text.lower()

            relation_type = self._match_relation_pattern(between_text)

            if relation_type:
                relations.append({
                    'subject': ent1['text'],
                    'subject_type': ent1['label'],
                    'predicate': relation_type,
                    'object': ent2['text'],
                    'object_type': ent2['label'],
                    'context': between_text,
                    'confidence': 0.8
                })

        return relations

    def _match_relation_pattern(self, text: str) -> str:
        for relation_type, patterns in self.relation_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    return relation_type
        return None

    def extract_dependency_relations(self, text: str) -> List[Dict[str, any]]:
        doc = self.nlp(text)
        relations = []

        for token in doc:
            if token.pos_ == "VERB":
                subject = None
                obj = None

                for child in token.children:
                    if child.dep_ in ["nsubj", "nsubjpass"]:
                        subject = child
                    elif child.dep_ in ["dobj", "pobj"]:
                        obj = child

                if subject and obj:
                    relations.append({
                        'subject': subject.text,
                        'predicate': token.text,
                        'object': obj.text,
                        'confidence': 0.7,
                        'method': 'dependency_parsing'
                    })

        return relations

    def extract_all_relations(self, text: str,
                              entity_pairs: List[Tuple[Dict, Dict]]) -> List[Dict[str, any]]:
        pattern_relations = self.extract_relations(text, entity_pairs)
        dependency_relations = self.extract_dependency_relations(text)

        all_relations = pattern_relations + dependency_relations

        return all_relations
