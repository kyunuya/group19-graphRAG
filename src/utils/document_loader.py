import os
from pathlib import Path
from typing import List, Dict
import json


class DocumentLoader:

    def __init__(self):
        self.supported_formats = ['.txt', '.md', '.json']

    def load_documents(self, input_path: str) -> List[Dict[str, str]]:
        path = Path(input_path)
        documents = []

        if path.is_file():
            doc = self.load_single_file(path)
            if doc:
                documents.append(doc)
        elif path.is_dir():
            for file_path in path.rglob('*'):
                if file_path.is_file() and file_path.suffix in self.supported_formats:
                    doc = self.load_single_file(file_path)
                    if doc:
                        documents.append(doc)

        return documents

    def load_single_file(self, file_path: Path) -> Dict[str, any]:
        try:
            if file_path.suffix == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    content = data.get('content', json.dumps(data))
                    return {
                        'content': content,
                        'metadata': {
                            'source': str(file_path),
                            'format': 'json'
                        }
                    }
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    return {
                        'content': content,
                        'metadata': {
                            'source': str(file_path),
                            'format': file_path.suffix[1:]
                        }
                    }
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None
