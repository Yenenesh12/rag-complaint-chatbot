"""
Simple Embedding Pipeline Module
Creates a basic vector store using TF-IDF for demonstration.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class SimpleTFIDFEmbedder:
    """
    Simple TF-IDF based embedder for text.
    """
    
    def __init__(self, max_features: int = 5000, ngram_range: Tuple[int, int] = (1, 2)):
        """
        Initialize the TF-IDF embedder.
        
        Args:
            max_features: Maximum number of features
            ngram_range: N-gram range for TF-IDF
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english',
            lowercase=True,
            strip_accents='ascii'
        )
        self.is_fitted = False
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Fit the vectorizer and transform texts to embeddings.
        
        Args:
            texts: List of text strings
            
        Returns:
            TF-IDF matrix
        """
        logger.info(f"Fitting TF-IDF vectorizer on {len(texts)} texts...")
        
        # Filter out empty texts
        valid_texts = [text for text in texts if text and len(text.strip()) > 0]
        
        if len(valid_texts) != len(texts):
            logger.warning(f"Filtered out {len(texts) - len(valid_texts)} empty texts")
        
        # Fit and transform
        embeddings = self.vectorizer.fit_transform(valid_texts)
        self.is_fitted = True
        
        logger.info(f"Generated TF-IDF embeddings shape: {embeddings.shape}")
        return embeddings.toarray()
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to embeddings using fitted vectorizer.
        
        Args:
            texts: List of text strings
            
        Returns:
            TF-IDF matrix
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Call fit_transform first.")
        
        valid_texts = [text for text in texts if text and len(text.strip()) > 0]
        embeddings = self.vectorizer.transform(valid_texts)
        return embeddings.toarray()


class SimpleVectorStore:
    """
    Simple vector store using cosine similarity search.
    """
    
    def __init__(self):
        """Initialize the vector store."""
        self.embeddings = None
        self.metadata = []
        self.embedding_dim = None
    
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict]):
        """
        Add embeddings and metadata to the vector store.
        
        Args:
            embeddings: NumPy array of embeddings
            metadata: List of metadata dictionaries
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        self.embeddings = embeddings
        self.metadata = metadata
        self.embedding_dim = embeddings.shape[1]
        
        logger.info(f"Added {len(embeddings)} embeddings to vector store")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[List[float], List[Dict]]:
        """
        Search for similar embeddings using cosine similarity.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            Tuple of (similarities, metadata_list)
        """
        if self.embeddings is None:
            raise ValueError("No embeddings in vector store")
        
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Calculate cosine similarities
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top k results
        top_indices = np.argsort(similarities)[::-1][:k]
        top_similarities = similarities[top_indices]
        
        # Get metadata for results
        result_metadata = [self.metadata[idx] for idx in top_indices]
        
        return top_similarities.tolist(), result_metadata
    
    def save(self, save_path: str):
        """
        Save the vector store to disk.
        
        Args:
            save_path: Directory path to save the vector store
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save embeddings
        embeddings_path = save_path / "embeddings.npy"
        np.save(embeddings_path, self.embeddings)
        
        # Save metadata
        metadata_path = save_path / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        # Save configuration
        config = {
            'embedding_dim': self.embedding_dim,
            'total_vectors': len(self.embeddings) if self.embeddings is not None else 0,
            'vector_store_type': 'simple_tfidf'
        }
        
        config_path = save_path / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Vector store saved to {save_path}")
    
    @classmethod
    def load(cls, load_path: str):
        """
        Load vector store from disk.
        
        Args:
            load_path: Directory path containing the vector store
            
        Returns:
            Loaded SimpleVectorStore instance
        """
        load_path = Path(load_path)
        
        # Create instance
        instance = cls()
        
        # Load embeddings
        embeddings_path = load_path / "embeddings.npy"
        instance.embeddings = np.load(embeddings_path)
        
        # Load metadata
        metadata_path = load_path / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            instance.metadata = pickle.load(f)
        
        # Load configuration
        config_path = load_path / "config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        instance.embedding_dim = config['embedding_dim']
        
        logger.info(f"Vector store loaded from {load_path}")
        return instance


class SimpleEmbeddingPipeline:
    """
    Simple embedding pipeline using TF-IDF.
    """
    
    def __init__(self, max_features: int = 5000):
        """
        Initialize the embedding pipeline.
        
        Args:
            max_features: Maximum TF-IDF features
        """
        self.embedder = SimpleTFIDFEmbedder(max_features=max_features)
        self.vector_store = None
    
    def create_vector_store(
        self, 
        chunks_df: pd.DataFrame,
        text_column: str = 'text'
    ) -> SimpleVectorStore:
        """
        Create vector store from text chunks.
        
        Args:
            chunks_df: DataFrame containing text chunks and metadata
            text_column: Column containing text to embed
            
        Returns:
            Populated SimpleVectorStore
        """
        logger.info("Creating vector store from text chunks...")
        
        # Extract texts and metadata
        texts = chunks_df[text_column].tolist()
        
        # Prepare metadata (exclude text to save space)
        metadata_columns = [col for col in chunks_df.columns if col != text_column]
        metadata = chunks_df[metadata_columns].to_dict('records')
        
        # Generate embeddings
        embeddings = self.embedder.fit_transform(texts)
        
        # Create vector store
        self.vector_store = SimpleVectorStore()
        
        # Add embeddings to vector store
        self.vector_store.add_embeddings(embeddings, metadata)
        
        logger.info("Vector store created successfully")
        return self.vector_store
    
    def save_pipeline(self, save_path: str = "vector_store"):
        """
        Save the complete pipeline.
        
        Args:
            save_path: Directory to save pipeline components
        """
        if self.vector_store is None:
            raise ValueError("No vector store to save. Create vector store first.")
        
        save_path = Path(save_path)
        
        # Save vector store
        self.vector_store.save(save_path)
        
        # Save TF-IDF vectorizer
        vectorizer_path = save_path / "tfidf_vectorizer.pkl"
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.embedder.vectorizer, f)
        
        # Save pipeline metadata
        pipeline_metadata = {
            'embedder_type': 'tfidf',
            'max_features': self.embedder.max_features,
            'ngram_range': self.embedder.ngram_range,
            'embedding_dim': self.vector_store.embedding_dim,
            'total_vectors': len(self.vector_store.embeddings),
            'creation_timestamp': pd.Timestamp.now().isoformat()
        }
        
        metadata_path = save_path / "pipeline_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(pipeline_metadata, f, indent=2)
        
        logger.info(f"Pipeline saved to {save_path}")
    
    def search_similar(self, query_text: str, k: int = 5) -> Tuple[List[float], List[Dict]]:
        """
        Search for similar texts.
        
        Args:
            query_text: Query text
            k: Number of results to return
            
        Returns:
            Tuple of (similarities, metadata_list)
        """
        if self.vector_store is None:
            raise ValueError("No vector store available. Create vector store first.")
        
        # Transform query to embedding
        query_embedding = self.embedder.transform([query_text])
        
        # Search
        return self.vector_store.search(query_embedding[0], k=k)


def main():
    """Main execution for embedding pipeline."""
    # Load processed chunks
    chunks_df = pd.read_csv("dataprocessed/text_chunks.csv")
    
    logger.info(f"Loaded {len(chunks_df)} text chunks")
    
    # Initialize pipeline
    pipeline = SimpleEmbeddingPipeline(max_features=5000)
    
    # Create vector store
    vector_store = pipeline.create_vector_store(chunks_df)
    
    # Save pipeline
    pipeline.save_pipeline("vector_store")
    
    logger.info("Embedding pipeline completed successfully!")
    
    # Test search functionality
    logger.info("Testing search functionality...")
    test_queries = [
        "credit card billing error",
        "unauthorized charges on my account", 
        "personal loan application issues",
        "savings account fees",
        "money transfer problems"
    ]
    
    for query in test_queries:
        similarities, results = pipeline.search_similar(query, k=3)
        
        logger.info(f"\nQuery: '{query}'")
        for i, (sim, result) in enumerate(zip(similarities, results)):
            product = result.get('product', 'N/A')
            logger.info(f"  {i+1}. Similarity: {sim:.3f}, Product: {product}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()