import os
import yaml
import re
from pathlib import Path
from dotenv import load_dotenv
from typing import Dict, Any

load_dotenv()


def _substitute_env_vars(value):
    if isinstance(value, str):
        pattern = r'\$\{([^}]+)\}|\$([A-Z_][A-Z0-9_]*)'

        def replacer(match):
            var_name = match.group(1) or match.group(2)
            return os.getenv(var_name, match.group(0))
        return re.sub(pattern, replacer, value)
    elif isinstance(value, dict):
        return {k: _substitute_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_substitute_env_vars(item) for item in value]
    else:
        return value


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    project_root = Path(__file__).parent.parent.parent
    config_file = project_root / config_path

    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    config = _substitute_env_vars(config)

    if config.get('llm', {}).get('provider') == 'auto':
        if os.getenv('GEMINI_API_KEY'):
            config['llm']['provider'] = 'gemini'
            config['llm']['api_key'] = os.getenv('GEMINI_API_KEY')
        elif os.getenv('OPENAI_API_KEY'):
            config['llm']['provider'] = 'openai'
            config['llm']['api_key'] = os.getenv('OPENAI_API_KEY')
        else:
            config['llm']['provider'] = 'ollama'
    else:
        if config['llm']['provider'] == 'gemini' and os.getenv('GEMINI_API_KEY'):
            config['llm']['api_key'] = os.getenv('GEMINI_API_KEY')
        elif config['llm']['provider'] == 'openai' and os.getenv('OPENAI_API_KEY'):
            config['llm']['api_key'] = os.getenv('OPENAI_API_KEY')

    if os.getenv('EMBEDDING_MODEL'):
        if 'embedding' not in config:
            config['embedding'] = {}
        config['embedding']['model_name'] = os.getenv('EMBEDDING_MODEL')

    if os.getenv('TOP_K_RETRIEVAL'):
        if 'retrieval' not in config:
            config['retrieval'] = {}
        config['retrieval']['top_k'] = int(os.getenv('TOP_K_RETRIEVAL'))

    return config


def get_project_root() -> Path:
    return Path(__file__).parent.parent.parent


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
