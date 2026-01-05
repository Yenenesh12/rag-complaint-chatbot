"""
Professional Retriever Implementation for CrediTrust RAG System
Handles semantic search and context retrieval with enterprise-grade reliability.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer
import logging
from pathlib import Path
import pickle
import json
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """Structured result from retrieval operation."""
    text: str
    similarity_score: float
    metadata: Dict
    source_id: str
    
class ProfessionalRetriever:
    """
    Enterprise-grade retriever for financial complaint analysis.
    
    Implements semantic search with configurable parameters,
    comprehensive logging, and robust error handling.
    """
    
    def __init__(
        self,
        vector_store_path: str = "vector_store",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.1,
        max_context_length: int = 4000
    ):
        """
        Initialize the professional retriever.
        
        Args:
            vector_store_path: Path to the pre-built vector store
            embedding_model: Sentence transformer model for query encoding
            similarity_threshold: Minimum similarity score for relevance
            max_context_length: Maximum characters in combined context
        """
        self.vector_store_path = Path(vector_store_path)
        self.embedding_model_name = embedding_model
        self.similarity_threshold = similarity_threshold
        self.max_context_length = max_context_length
        
        # Initialize components
        self.embedding_model = None
        self.vector_store = None
        self.vectorizer = None
        self.chunks_df = None
        
        # Performance metrics
        self.retrieval_stats = {
            "total_queries": 0,
            "successful_retrievals": 0,
            "average_similarity": 0.0,
            "context_truncations": 0
        }
        
        self._load_components()
    
    def _load_components(self) -> None:
        """Load all required components with comprehensive error handling."""
        try:
            logger.info("Loading retriever components...")
            
            # Load embedding model
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            logger.info(f"✓ Loaded embedding model: {self.embedding_model_name}")
            
            # Load vector store configuration
            config_path = self.vector_store_path / "config.json"
            if config_path.exists():
                with open(config_path, 'r') as f:
                    self.vector_config = json.load(f)
                logger.info("✓ Loaded vector store configuration")
            
            # Load embeddings and metadata
            self._load_vector_store()
            
            # Load source text data
            self._load_source_data()
            
            logger.info("✓ Retriever initialization complete")
            
        except Exception as e:
            logger.error(f"Failed to initialize retriever: {e}")
            raise RuntimeError(f"Retriever initialization failed: {e}")
    
    def _load_vector_store(self) -> None:
        """Load the pre-built vector store."""
        try:
            # Load embeddings
            embeddings_path = self.vector_store_path / "embeddings.npy"
            if embeddings_path.exists():
                self.embeddings = np.load(embeddings_path)
                logger.info(f"✓ Loaded embeddings: {self.embeddings.shape}")
            else:
                raise FileNotFoundError("Embeddings file not found")
            
            # Load metadata
            metadata_path = self.vector_store_path / "metadata.pkl"
            if metadata_path.exists():
                with open(metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)
                logger.info(f"✓ Loaded metadata for {len(self.metadata)} chunks")
            else:
                raise FileNotFoundError("Metadata file not found")
            
            # Load TF-IDF vectorizer for fallback
            vectorizer_path = self.vector_store_path / "tfidf_vectorizer.pkl"
            if vectorizer_path.exists():
                with open(vectorizer_path, 'rb') as f:
                    self.vectorizer = pickle.load(f)
                logger.info("✓ Loaded TF-IDF vectorizer for fallback")
                
        except Exception as e:
            logger.error(f"Failed to load vector store: {e}")
            raise
    
    def _load_source_data(self) -> None:
        """Load source text data for full context retrieval."""
        try:
            chunks_path = Path("dataprocessed/text_chunks.csv")
            if chunks_path.exists():
                self.chunks_df = pd.read_csv(chunks_path)
                logger.info(f"✓ Loaded {len(self.chunks_df)} source text chunks")
            else:
                logger.warning("Source chunks file not found, using metadata only")
                
        except Exception as e:
            logger.warning(f"Could not load source data: {e}")
    
    def retrieve(
        self, 
        user_question: str, 
        k: int = 5,
        use_transformer: bool = True
    ) -> List[RetrievalResult]:
        """
        Retrieve top-k most relevant chunks for the user question.
        
        Args:
            user_question: User's query string
            k: Number of chunks to retrieve
            use_transformer: Whether to use transformer embeddings (vs TF-IDF fallback)
            
        Returns:
            List of RetrievalResult objects with text, scores, and metadata
        """
        self.retrieval_stats["total_queries"] += 1
        
        try:
            # Input validation
            if not user_question or not user_question.strip():
                logger.warning("Empty query received")
                return []
            
            # Check what type of embeddings we have in the vector store
            store_type = getattr(self, 'vector_config', {}).get('vector_store_type', 'unknown')
            
            if use_transformer and self.embedding_model and store_type != 'simple_tfidf':
                # Use transformer embeddings if available
                query_embedding = self._embed_query_transformer(user_question)
                similarities = self._compute_similarities_transformer(query_embedding)
            else:
                # Use TF-IDF (either by choice or because that's what we have)
                if store_type == 'simple_tfidf' and use_transformer:
                    logger.info("Vector store uses TF-IDF, switching to TF-IDF similarity")
                
                query_embedding = self._embed_query_tfidf(user_question)
                similarities = self._compute_similarities_tfidf(query_embedding)
            
            # Get top-k results
            top_indices = np.argsort(similarities)[::-1][:k]
            top_similarities = similarities[top_indices]
            
            # Filter by similarity threshold
            valid_results = []
            for idx, similarity in zip(top_indices, top_similarities):
                if similarity >= self.similarity_threshold:
                    result = self._create_retrieval_result(idx, similarity)
                    if result:
                        valid_results.append(result)
            
            # Update statistics
            if valid_results:
                self.retrieval_stats["successful_retrievals"] += 1
                avg_sim = np.mean([r.similarity_score for r in valid_results])
                self.retrieval_stats["average_similarity"] = (
                    (self.retrieval_stats["average_similarity"] * (self.retrieval_stats["successful_retrievals"] - 1) + avg_sim) /
                    self.retrieval_stats["successful_retrievals"]
                )
            
            logger.info(f"Retrieved {len(valid_results)} relevant chunks for query: {user_question[:50]}...")
            return valid_results
            
        except Exception as e:
            logger.error(f"Retrieval failed for query '{user_question[:50]}...': {e}")
            return []
    
    def _embed_query_transformer(self, query: str) -> np.ndarray:
        """Embed query using sentence transformer."""
        try:
            embedding = self.embedding_model.encode([query], normalize_embeddings=True)
            return embedding[0]
        except Exception as e:
            logger.error(f"Transformer embedding failed: {e}")
            raise
    
    def _embed_query_tfidf(self, query: str) -> np.ndarray:
        """Embed query using TF-IDF vectorizer (fallback)."""
        try:
            if self.vectorizer:
                embedding = self.vectorizer.transform([query])
                return embedding.toarray()[0]
            else:
                raise ValueError("TF-IDF vectorizer not available")
        except Exception as e:
            logger.error(f"TF-IDF embedding failed: {e}")
            raise
    
    def _compute_similarities_transformer(self, query_embedding: np.ndarray) -> np.ndarray:
        """Compute cosine similarities using transformer embeddings."""
        try:
            # Check if we have transformer embeddings or TF-IDF
            if hasattr(self, 'vector_config') and self.vector_config.get('vector_store_type') == 'simple_tfidf':
                logger.warning("Vector store contains TF-IDF embeddings, falling back to TF-IDF similarity")
                # Convert transformer query to TF-IDF space
                if self.vectorizer:
                    # This is a workaround - ideally we'd have transformer embeddings in the store
                    return self._compute_similarities_tfidf(query_embedding)
                else:
                    raise ValueError("No TF-IDF vectorizer available for fallback")
            
            # For actual transformer embeddings (when available)
            # Normalize embeddings for cosine similarity
            query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
            doc_norms = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8)
            
            # Compute cosine similarities
            similarities = np.dot(doc_norms, query_norm)
            return similarities
            
        except Exception as e:
            logger.error(f"Transformer similarity computation failed: {e}")
            # Fallback to TF-IDF if available
            if self.vectorizer:
                logger.info("Falling back to TF-IDF similarity computation")
                return self._compute_similarities_tfidf(query_embedding)
            return np.zeros(len(self.embeddings))
    
    def _compute_similarities_tfidf(self, query_embedding: np.ndarray) -> np.ndarray:
        """Compute cosine similarities using TF-IDF embeddings."""
        try:
            # Normalize embeddings
            query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
            doc_norms = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8)
            
            # Compute cosine similarities
            similarities = np.dot(doc_norms, query_norm)
            return similarities
            
        except Exception as e:
            logger.error(f"Similarity computation failed: {e}")
            return np.zeros(len(self.embeddings))
    
    def _create_retrieval_result(self, idx: int, similarity: float) -> Optional[RetrievalResult]:
        """Create a structured retrieval result."""
        try:
            # Get metadata
            metadata = self.metadata[idx] if idx < len(self.metadata) else {}
            
            # Get full text from chunks dataframe
            text = ""
            if self.chunks_df is not None and idx < len(self.chunks_df):
                text = self.chunks_df.iloc[idx].get('text', '')
            
            # Fallback to metadata if no chunks dataframe
            if not text and 'text' in metadata:
                text = metadata['text']
            
            if not text:
                logger.warning(f"No text found for index {idx}")
                return None
            
            # Create source ID
            source_id = metadata.get('complaint_id', f'CHUNK-{idx:06d}')
            
            return RetrievalResult(
                text=text,
                similarity_score=float(similarity),
                metadata=metadata,
                source_id=source_id
            )
            
        except Exception as e:
            logger.error(f"Failed to create retrieval result for index {idx}: {e}")
            return None
    
    def get_context_string(
        self, 
        results: List[RetrievalResult],
        include_metadata: bool = True
    ) -> str:
        """
        Format retrieval results into a context string for the LLM.
        
        Args:
            results: List of retrieval results
            include_metadata: Whether to include source metadata
            
        Returns:
            Formatted context string
        """
        if not results:
            return "No relevant information found."
        
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(results, 1):
            # Format the chunk
            if include_metadata:
                chunk_header = f"Source {i} [ID: {result.source_id}]:"
                product = result.metadata.get('product', 'Unknown Product')
                company = result.metadata.get('company', 'Unknown Company')
                
                chunk_text = f"{chunk_header}\nProduct: {product}\nCompany: {company}\nContent: {result.text}\n"
            else:
                chunk_text = f"Source {i}: {result.text}\n"
            
            # Check length constraints
            if current_length + len(chunk_text) > self.max_context_length:
                self.retrieval_stats["context_truncations"] += 1
                logger.warning("Context truncated due to length constraints")
                break
            
            context_parts.append(chunk_text)
            current_length += len(chunk_text)
        
        return "\n".join(context_parts)
    
    def get_retrieval_stats(self) -> Dict:
        """Get retrieval performance statistics."""
        stats = self.retrieval_stats.copy()
        
        # Calculate success rate
        if stats["total_queries"] > 0:
            stats["success_rate"] = stats["successful_retrievals"] / stats["total_queries"]
        else:
            stats["success_rate"] = 0.0
        
        return stats
    
    def validate_setup(self) -> Dict[str, bool]:
        """Validate that all components are properly loaded."""
        validation = {
            "embedding_model_loaded": self.embedding_model is not None,
            "embeddings_loaded": hasattr(self, 'embeddings') and self.embeddings is not None,
            "metadata_loaded": hasattr(self, 'metadata') and self.metadata is not None,
            "source_data_loaded": self.chunks_df is not None,
            "vectorizer_available": self.vectorizer is not None
        }
        
        all_valid = all(validation.values())
        validation["all_components_valid"] = all_valid
        
        return validation


def main():
    """Test the retriever implementation."""
    try:
        # Initialize retriever
        retriever = ProfessionalRetriever()
        
        # Validate setup
        validation = retriever.validate_setup()
        print("Component Validation:")
        for component, status in validation.items():
            status_icon = "✓" if status else "✗"
            print(f"  {status_icon} {component}: {status}")
        
        if not validation["all_components_valid"]:
            print("\n⚠️  Some components failed validation. Check logs for details.")
            return
        
        # Test queries
        test_queries = [
            "What are the main credit card billing issues?",
            "Are there problems with personal loan applications?",
            "What unauthorized charge complaints do we have?",
            "Tell me about savings account fees",
            "What money transfer issues are customers reporting?"
        ]
        
        print(f"\n🔍 Testing Retriever with {len(test_queries)} queries:")
        print("=" * 60)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{i}. Query: {query}")
            
            # Retrieve results
            results = retriever.retrieve(query, k=3)
            
            if results:
                print(f"   Found {len(results)} relevant chunks:")
                for j, result in enumerate(results, 1):
                    product = result.metadata.get('product', 'Unknown')
                    print(f"     {j}. {result.source_id} ({product}) - Similarity: {result.similarity_score:.3f}")
                    print(f"        Preview: {result.text[:80]}...")
            else:
                print("   No relevant results found")
        
        # Show statistics
        stats = retriever.get_retrieval_stats()
        print(f"\n📊 Retrieval Statistics:")
        print(f"   Total Queries: {stats['total_queries']}")
        print(f"   Successful Retrievals: {stats['successful_retrievals']}")
        print(f"   Success Rate: {stats['success_rate']:.1%}")
        print(f"   Average Similarity: {stats['average_similarity']:.3f}")
        
        print("\n✅ Retriever testing completed successfully!")
        
    except Exception as e:
        print(f"❌ Retriever testing failed: {e}")
        logger.exception("Full error traceback:")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()