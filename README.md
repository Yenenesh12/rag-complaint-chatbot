# CrediTrust RAG Chatbot - Data Preparation Pipeline

## Project Overview
This project builds a robust data preprocessing and vector indexing pipeline for a Retrieval-Augmented Generation (RAG) chatbot using CFPB customer complaint data. The chatbot will provide actionable insights for five financial products: Credit Cards, Personal Loans, Savings Accounts, Money Transfers, and Buy Now Pay Later (BNPL).

## Project Structure
```
├── .vscode/
│   └── settings.json
├── .github/
│   └── workflows/
│       └── unittests.yml
├── data/
│   ├── raw/                       # Original CFPB dataset
│   └── processed/                 # Cleaned and filtered data
├── vector_store/                  # Persisted FAISS/ChromaDB index
├── notebooks/                     # Jupyter notebooks for EDA
│   ├── __init__.py
│   └── README.md
├── src/                          # Source code modules
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── text_processing.py
│   ├── embedding_pipeline.py
│   └── vector_store.py
├── tests/                        # Unit tests
│   ├── __init__.py
├── app.py                        # Gradio/Streamlit interface
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup Instructions

1. Create and activate virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download CFPB dataset and place in `data/raw/`

## Usage

### Task 1: EDA and Data Preprocessing
```bash
python src/data_preprocessing.py
```

### Task 2: Vector Indexing
```bash
python src/embedding_pipeline.py
```

## Design Decisions

### Sampling Strategy
- Stratified sampling ensures proportional representation across all five product categories
- Sample size: 10,000-15,000 complaints for optimal balance between coverage and processing efficiency

### Text Chunking
- RecursiveCharacterTextSplitter with optimized chunk_size and chunk_overlap
- Preserves semantic coherence while maintaining manageable chunk sizes

### Embedding Model
- sentence-transformers/all-MiniLM-L6-v2 selected for:
  - Strong semantic understanding
  - Computational efficiency
  - Proven performance on customer service text

### Vector Store
- FAISS chosen for high-performance similarity search
- Metadata preservation for traceability to original complaints