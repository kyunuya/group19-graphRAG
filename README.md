# GraphRAG vs. Baseline RAG for Multi-Hop QA

This project investigates whether augmenting Retrieval-Augmented Generation (RAG) with a knowledge graph—**GraphRAG**—improves performance on complex, multi-hop question answering tasks compared to a standard vector-based baseline.

The system uses **Google Gemini 2.0 Flash** as the LLM and **Neo4j AuraDB** for both vector storage and knowledge graph management.

## Features

*   **Baseline RAG**: Standard vector similarity search using `all-MiniLM-L6-v2` embeddings.
*   **GraphRAG**: Dual-path retrieval combining vector search with knowledge graph traversal (1-hop/2-hop expansion).
*   **Knowledge Graph Construction**: Automated entity extraction (NER) and relation linking using SpaCy.
*   **Comprehensive Evaluation**: Metrics for Grounding, ROUGE, BERTScore, and Latency.

## Prerequisites

*   Python 3.9+
*   [Neo4j AuraDB](https://neo4j.com/cloud/aura/) (Free tier is sufficient)
*   Google AI Studio API Key (Gemini)

## Setup

1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Environment Setup:**
    Create a `.env` file in the root directory with your credentials:
    ```env
    GOOGLE_API_KEY=your_gemini_api_key
    NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
    NEO4J_USERNAME=neo4j
    NEO4J_PASSWORD=your_password
    ```

## Data Preparation

Before running evaluations, you need to process your raw documents into chunks and ingest them into the system.

```bash
python src/data_preparation.py \
  --input data/raw \
  --output data/processed \
  --config config/config.yaml
```

*   **Input**: Directory containing raw text/PDF files.
*   **Output**: JSON files containing processed chunks and metadata.

## Running Evaluations

Evaluations are run using the `src.evaluation.evaluate` module. You can run evaluations for different datasets by pointing to the appropriate benchmark files and vector collections.

### 1. Multi-Hop QA Evaluation
Run the comparison on the complex reasoning dataset:

```bash
python -m src.evaluation.evaluate \
  --benchmark data/multihop_qa/test_qa.json \
  --chunks data/multihop_qa/chunks.json \
  --config config/config.yaml \
  --output results/multihop_qa_evaluation.json \
  --systems baseline graphrag \
  --vector-collection multihop_qa_chunks \
  --max-questions 25
```

### 2. Tech-QA Evaluation
Run the comparison on the single-hop technical support dataset:

```bash
python -m src.evaluation.evaluate \
  --benchmark data/tech_qa/test_qa.json \
  --chunks data/tech_qa/chunks.json \
  --config config/config.yaml \
  --output results/tech_qa_evaluation.json \
  --systems baseline graphrag \
  --vector-collection tech_qa_chunks \
  --max-questions 11
```

### Command Arguments Explained
*   `--benchmark`: Path to the JSON file containing test questions and ground truth answers.
*   `--chunks`: Path to the processed text chunks JSON.
*   `--vector-collection`: Name of the Neo4j vector index to query.
*   `--systems`: Which systems to evaluate (`baseline`, `graphrag`, or both).
*   `--max-questions`: Limit the number of questions (useful for testing or API quotas).

## Project Structure

```text
.
├── config/                 # Configuration files
│   └── config.yaml
├── data/                   # Data storage
│   ├── raw/                # Raw input documents
│   ├── processed/          # Chunked JSONs
│   ├── tech_qa/            # Tech-QA specific data
│   └── multihop_qa/        # Multi-Hop QA specific data
├── results/                # Evaluation output JSONs
├── src/
│   ├── data_preparation.py # ETL script
│   ├── evaluation/         # Evaluation logic
│   │   └── evaluate.py     # Main evaluation entry point
│   └── utils/              # Helper modules (Neo4j, Text processing, etc.)
├── .env                    # API keys (not committed)
└── README.md
```

## Datasets

*   **Tech-QA**: [HuggingFace Link](https://huggingface.co/datasets/rojagtap/tech-qa) - IBM Technical Support domain.
*   **Multi-Hop QA**: [HuggingFace Link](https://huggingface.co/datasets/khaimaitien/qa-expert-multi-hop-qa-V1.0) - Complex cross-document reasoning.
