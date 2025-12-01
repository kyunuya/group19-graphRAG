import spacy
from typing import List, Dict, Tuple
from collections import defaultdict


class NERExtractor:
    def __init__(self, model_name: str = "en_core_web_lg",
                 entity_types: List[str] = None,
                 min_confidence: float = 0.5):
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"Model {model_name} not found. Please run: python -m spacy download {model_name}")
            raise

        self.entity_types = entity_types
        self.min_confidence = min_confidence

    def extract_entities(self, text: str) -> List[Dict[str, any]]:
        doc = self.nlp(text)
        entities = []

        for ent in doc.ents:
            if self.entity_types and ent.label_ not in self.entity_types:
                continue

            entity = {
                'text': ent.text,
                'label': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char,
                'confidence': 1.0
            }
            entities.append(entity)

        return entities

    def extract_entities_with_context(self, text: str,
                                      context_window: int = 50) -> List[Dict[str, any]]:
        entities = self.extract_entities(text)

        for entity in entities:
            start = max(0, entity['start'] - context_window)
            end = min(len(text), entity['end'] + context_window)
            entity['context'] = text[start:end]

        return entities

    def extract_entity_mentions(self, text: str) -> Dict[str, List[str]]:
        entities = self.extract_entities(text)
        mentions = defaultdict(list)

        for entity in entities:
            mentions[entity['label']].append(entity['text'])

        return dict(mentions)

    def extract_entity_pairs(self, text: str,
                             max_distance: int = 3) -> List[Tuple[Dict, Dict]]:
        doc = self.nlp(text)
        entities = []

        for ent in doc.ents:
            if self.entity_types and ent.label_ not in self.entity_types:
                continue

            entities.append({
                'text': ent.text,
                'label': ent.label_,
                'start_token': ent.start,
                'end_token': ent.end
            })

        pairs = []
        for i, ent1 in enumerate(entities):
            for ent2 in entities[i + 1:]:
                distance = abs(ent1['start_token'] - ent2['end_token'])
                if distance <= max_distance:
                    pairs.append((ent1, ent2))

        return pairs
