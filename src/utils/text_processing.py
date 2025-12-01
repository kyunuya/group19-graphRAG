import re
from typing import List, Dict
import tiktoken


def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\.\,\?\!\-\:\;]', '', text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50,
               encoding_name: str = "cl100k_base") -> List[Dict[str, any]]:
    try:
        encoding = tiktoken.get_encoding(encoding_name)
    except (KeyError, ValueError) as e:
        print(f"Warning: Could not load encoding '{encoding_name}': {e}. Using word-based chunking.")
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunks.append({
                'text': ' '.join(chunk_words),
                'start_idx': i,
                'end_idx': min(i + chunk_size, len(words))
            })
        return chunks

    tokens = encoding.encode(text)
    chunks = []

    for i in range(0, len(tokens), chunk_size - overlap):
        chunk_tokens = tokens[i:i + chunk_size]
        chunk_text = encoding.decode(chunk_tokens)

        chunks.append({
            'text': chunk_text,
            'start_idx': i,
            'end_idx': min(i + chunk_size, len(tokens)),
            'token_count': len(chunk_tokens)
        })

    return chunks


def extract_sentences(text: str) -> List[str]:
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]
