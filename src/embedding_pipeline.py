"""
Embedding Pipeline Module
Handles text embedding generation and vector store creation.
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging
from tqdm import tqdm
import time

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """
    Generate embeddings using sentence-transformers models.
    Optimized for customer complaint text.
    """
    
    def __init__(
        self, 
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32
    ):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device for computation ('cpu' or 'cuda')
            batch_size: Batch size for embedding generation
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def generate_embeddings(
        self, 
        texts: List[str], 
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            show_progress: Whether to show progress bar
            
        Returns:
            NumPy array of embeddings
        """
        logger.info(f"Generating embeddings for {len(texts)} texts...")
        
        # Filter out empty texts
        valid_texts = [text for text in texts if text and len(text.strip()) > 0]
        
        if len(valid_texts) != len(texts):
            logger.warning(f"Filtered out {len(texts) - len(valid_texts)} empty texts")
        
        # Generate embeddings in batches
        embeddings = self.model.encode(
            valid_texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalization for better similarity
        )
        
        logger.info(f"Generated embeddings shape: {embeddings.shape}")
        return embeddings
    
    def benchmark_model(self, sample_texts: List[str]) -> Dict:
        """
        Benchmark embedding generation performance.
        
        Args:
            sample_texts: Sample texts for benchmarking
            
        Returns:
            Performance metrics
        """
        logger.info("Benchmarking embedding generation...")
        
        # Use subset for benchmarking
        benchmark_texts = sample_texts[:100]
        
        start_time = time.time()
        embeddings = self.generate_embeddings(benchmark_texts, show_progress=False)
        end_time = time.time()
        
        metrics = {
            'texts_processed': len(benchmark_texts),
            'total_time_seconds': end_time - start_time,
            'texts_per_second': len(benchmark_texts) / (end_time - start_time),
            'embedding_dimension': embeddings.shape[1],
            'model_name': self.model_name,
            'device': self.device,
            'batch_size': self.batch_size
        }
        
        logger.info(f"Benchmark results: {metrics['texts_per_second']:.2f} texts/second")
        return metrics


class FAISSVectorStore:
    """
    FAISS-based vector store for efficient similarity search.
    """
    
    def __init__(
        self, 
        embedding_dim: int,
        index_type: str = "IndexFlatIP",  # Inner Product for normalized vectors
        metric: str = "METRIC_INNER_PRODUCT"
    ):
        """
        Initialize FAISS vector store.
        
        Args:
            embedding_dim: Dimension of embeddings
            index_type: FAISS index type
            metric: Distance metric
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.metric = metric
        
        # Initialize FAISS index
        if index_type == "IndexFlatIP":
            self.index = faiss.IndexFlatIP(embedding_dim)
        elif index_type == "IndexFlatL2":
            self.index = faiss.IndexFlatL2(embedding_dim)
        elif index_type == "IndexIVFFlat":
            # For larger datasets, use IVF (Inverted File) index
            quantizer = faiss.IndexFlatIP(embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, embedding_dim, 100)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        self.metadata = []
        self.is_trained = False
        
        logger.info(f"Initialized FAISS index: {index_type} with dimension {embedding_dim}")
    
    def add_embeddings(
        self, 
        embeddings: np.ndarray, 
        metadata: List[Dict]
    ):
        """
        Add embeddings and metadata to the vector store.
        
        Args:
            embeddings: NumPy array of embeddings
            metadata: List of metadata dictionaries
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        # Ensure embeddings are float32 (FAISS requirement)
        embeddings = embeddings.astype(np.float32)
        
        # Train index if necessary (for IVF indices)
        if not self.is_trained and hasattr(self.index, 'train'):
            logger.info("Training FAISS index...")
            self.index.train(embeddings)
            self.is_trained = True
        
        # Add embeddings to index
        self.index.add(embeddings)
        
        # Store metadata
        self.metadata.extend(metadata)
        
        logger.info(f"Added {len(embeddings)} embeddings to vector store. Total: {self.index.ntotal}")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5
    ) -> Tuple[List[float], List[Dict]]:
        """
        Search for similar embeddings.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            Tuple of (similarities, metadata_list)
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        query_embedding = query_embedding.astype(np.float32)
        
        # Search
        similarities, indices = self.index.search(query_embedding, k)
        
        # Get metadata for results
        result_metadata = []
        for idx in indices[0]:
            if 0 <= idx < len(self.metadata):
                result_metadata.append(self.metadata[idx])
            else:
                result_metadata.append({})
        
        return similarities[0].tolist(), result_metadata
    
    def save(self, save_path: str):
        """
        Save the vector store to disk.
        
        Args:
            save_path: Directory path to save the vector store
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_path = save_path / "faiss_index.bin"
        faiss.write_index(self.index, str(index_path))
        
        # Save metadata
        metadata_path = save_path / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        # Save configuration
        config = {
            'embedding_dim': self.embedding_dim,
            'index_type': self.index_type,
            'metric': self.metric,
            'total_vectors': self.index.ntotal,
            'is_trained': self.is_trained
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
            Loaded FAISSVectorStore instance
        """
        load_path = Path(load_path)
        
        # Load configuration
        config_path = load_path / "config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Create instance
        instance = cls(
            embedding_dim=config['embedding_dim'],
            index_type=config['index_type'],
            metric=config['metric']
        )
        
        # Load FAISS index
        index_path = load_path / "faiss_index.bin"
        instance.index = faiss.read_index(str(index_path))
        
        # Load metadata
        metadata_path = load_path / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            instance.metadata = pickle.load(f)
        
        instance.is_trained = config['is_trained']
        
        logger.info(f"Vector store loaded from {load_path}")
        return instance


class EmbeddingPipeline:
    """
    Complete embedding pipeline for complaint data.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32
    ):
        """
        Initialize the embedding pipeline.
        
        Args:
            model_name: Embedding model name
            device: Computation device
            batch_size: Batch size for processing
        """
        self.embedding_generator = EmbeddingGenerator(
            model_name=model_name,
            device=device,
            batch_size=batch_size
        )
        
        self.vector_store = None
        self.model_name = model_name
    
    def create_vector_store(
        self, 
        chunks_df: pd.DataFrame,
        text_column: str = 'text'
    ) -> FAISSVectorStore:
        """
        Create vector store from text chunks.
        
        Args:
            chunks_df: DataFrame containing text chunks and metadata
            text_column: Column containing text to embed
            
        Returns:
            Populated FAISSVectorStore
        """
        logger.info("Creating vector store from text chunks...")
        
        # Extract texts and metadata
        texts = chunks_df[text_column].tolist()
        
        # Prepare metadata (exclude text to save space)
        metadata_columns = [col for col in chunks_df.columns if col != text_column]
        metadata = chunks_df[metadata_columns].to_dict('records')
        
        # Generate embeddings
        embeddings = self.embedding_generator.generate_embeddings(texts)
        
        # Create vector store
        self.vector_store = FAISSVectorStore(
            embedding_dim=self.embedding_generator.embedding_dim
        )
        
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
        
        # Save pipeline metadata
        pipeline_metadata = {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_generator.embedding_dim,
            'device': self.embedding_generator.device,
            'batch_size': self.embedding_generator.batch_size,
            'total_vectors': self.vector_store.index.ntotal,
            'creation_timestamp': pd.Timestamp.now().isoformat()
        }
        
        metadata_path = save_path / "pipeline_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(pipeline_metadata, f, indent=2)
        
        logger.info(f"Pipeline saved to {save_path}")
    
    def benchmark_pipeline(self, sample_texts: List[str]) -> Dict:
        """
        Benchmark the complete pipeline performance.
        
        Args:
            sample_texts: Sample texts for benchmarking
            
        Returns:
            Performance metrics
        """
        return self.embedding_generator.benchmark_model(sample_texts)


def main():
    """Main execution for embedding pipeline."""
    # Load processed chunks
    chunks_df = pd.read_csv("dataprocessed/text_chunks.csv")
    
    logger.info(f"Loaded {len(chunks_df)} text chunks")
    
    # Initialize pipeline
    pipeline = EmbeddingPipeline(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",  # Change to "cuda" if GPU available
        batch_size=32
    )
    
    # Benchmark performance
    sample_texts = chunks_df['text'].head(100).tolist()
    benchmark_results = pipeline.benchmark_pipeline(sample_texts)
    
    # Create vector store
    vector_store = pipeline.create_vector_store(chunks_df)
    
    # Save pipeline
    pipeline.save_pipeline("vector_store")
    
    # Save benchmark results
    benchmark_path = Path("dataprocessed/embedding_benchmark.json")
    with open(benchmark_path, 'w') as f:
        json.dump(benchmark_results, f, indent=2)
    
    logger.info("Embedding pipeline completed successfully!")
    
    # Test search functionality
    logger.info("Testing search functionality...")
    test_query = "credit card billing error"
    query_embedding = pipeline.embedding_generator.generate_embeddings([test_query])
    similarities, results = vector_store.search(query_embedding[0], k=3)
    
    logger.info("Sample search results:")
    for i, (sim, result) in enumerate(zip(similarities, results)):
        logger.info(f"  {i+1}. Similarity: {sim:.3f}, Product: {result.get('product', 'N/A')}")


if __name__ == "__main__":
    main()