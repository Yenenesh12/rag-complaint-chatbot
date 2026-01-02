"""
RAG System Demonstration
Shows how to use the created vector store for complaint retrieval.
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from typing import List, Dict, Tuple
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from simple_embedding_pipeline import SimpleEmbeddingPipeline, SimpleVectorStore

class RAGComplaintSystem:
    """
    Simple RAG system for complaint retrieval and analysis.
    """
    
    def __init__(self, vector_store_path: str = "vector_store"):
        """
        Initialize the RAG system.
        
        Args:
            vector_store_path: Path to the saved vector store
        """
        self.vector_store_path = Path(vector_store_path)
        self.vector_store = None
        self.vectorizer = None
        self.chunks_df = None
        self.load_system()
    
    def load_system(self):
        """Load the vector store and associated components."""
        print("Loading RAG system components...")
        
        # Load vector store
        self.vector_store = SimpleVectorStore.load(self.vector_store_path)
        
        # Load TF-IDF vectorizer
        vectorizer_path = self.vector_store_path / "tfidf_vectorizer.pkl"
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        # Load chunks data for full text retrieval
        self.chunks_df = pd.read_csv("dataprocessed/text_chunks.csv")
        
        print(f"✓ Loaded vector store with {len(self.vector_store.embeddings)} embeddings")
        print(f"✓ Loaded {len(self.chunks_df)} text chunks")
    
    def search_complaints(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for relevant complaints based on query.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant complaint information
        """
        # Transform query to embedding
        query_embedding = self.vectorizer.transform([query])
        
        # Search vector store
        similarities, metadata_list = self.vector_store.search(query_embedding[0], k=k)
        
        # Enrich results with full text
        results = []
        for i, (similarity, metadata) in enumerate(zip(similarities, metadata_list)):
            # Find full text from chunks dataframe
            chunk_idx = metadata.get('original_index', -1)
            if chunk_idx >= 0 and chunk_idx < len(self.chunks_df):
                full_text = self.chunks_df.iloc[chunk_idx]['text']
            else:
                full_text = "Text not available"
            
            result = {
                'rank': i + 1,
                'similarity': round(similarity, 3),
                'product': metadata.get('product', 'Unknown'),
                'company': metadata.get('company', 'Unknown'),
                'state': metadata.get('state', 'Unknown'),
                'issue': metadata.get('issue', 'Unknown'),
                'complaint_id': metadata.get('complaint_id', 'Unknown'),
                'text_preview': full_text[:200] + "..." if len(full_text) > 200 else full_text,
                'full_text': full_text
            }
            results.append(result)
        
        return results
    
    def analyze_query_results(self, query: str, k: int = 10) -> Dict:
        """
        Analyze search results for a query.
        
        Args:
            query: Search query
            k: Number of results to analyze
            
        Returns:
            Analysis summary
        """
        results = self.search_complaints(query, k=k)
        
        # Analyze product distribution
        product_counts = {}
        for result in results:
            product = result['product']
            product_counts[product] = product_counts.get(product, 0) + 1
        
        # Analyze similarity scores
        similarities = [result['similarity'] for result in results]
        
        analysis = {
            'query': query,
            'total_results': len(results),
            'avg_similarity': round(np.mean(similarities), 3),
            'max_similarity': round(max(similarities), 3),
            'min_similarity': round(min(similarities), 3),
            'product_distribution': product_counts,
            'top_products': sorted(product_counts.items(), key=lambda x: x[1], reverse=True)
        }
        
        return analysis
    
    def demonstrate_rag_capabilities(self):
        """Demonstrate various RAG system capabilities."""
        print("\n" + "="*60)
        print("RAG COMPLAINT SYSTEM DEMONSTRATION")
        print("="*60)
        
        # Test queries representing different use cases
        test_queries = [
            {
                'query': 'credit card billing error unauthorized charges',
                'description': 'Credit card billing issues'
            },
            {
                'query': 'personal loan application denied unfair',
                'description': 'Personal loan application problems'
            },
            {
                'query': 'savings account fees unexpected charges',
                'description': 'Savings account fee disputes'
            },
            {
                'query': 'money transfer failed international',
                'description': 'Money transfer failures'
            },
            {
                'query': 'buy now pay later payment issues',
                'description': 'BNPL payment problems'
            }
        ]
        
        for i, test_case in enumerate(test_queries, 1):
            print(f"\n{i}. {test_case['description']}")
            print(f"Query: '{test_case['query']}'")
            print("-" * 50)
            
            # Get search results
            results = self.search_complaints(test_case['query'], k=3)
            
            # Display top results
            for result in results:
                print(f"Rank {result['rank']}: {result['product']} (Similarity: {result['similarity']})")
                print(f"  Issue: {result['issue']}")
                print(f"  Preview: {result['text_preview']}")
                print()
            
            # Show analysis
            analysis = self.analyze_query_results(test_case['query'], k=10)
            print(f"Analysis: Avg similarity: {analysis['avg_similarity']}, "
                  f"Top product: {analysis['top_products'][0][0]} ({analysis['top_products'][0][1]} matches)")
            print()
    
    def interactive_search(self):
        """Interactive search interface."""
        print("\n" + "="*60)
        print("INTERACTIVE RAG SEARCH")
        print("="*60)
        print("Enter queries to search complaints (type 'quit' to exit)")
        print("Example queries:")
        print("  - 'credit card fraud'")
        print("  - 'loan application rejected'")
        print("  - 'account fees too high'")
        print()
        
        while True:
            query = input("Enter your query: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not query:
                print("Please enter a valid query.")
                continue
            
            print(f"\nSearching for: '{query}'")
            print("-" * 40)
            
            try:
                results = self.search_complaints(query, k=5)
                
                if not results:
                    print("No results found.")
                    continue
                
                for result in results:
                    print(f"{result['rank']}. {result['product']} (Score: {result['similarity']})")
                    print(f"   Company: {result['company']}")
                    print(f"   Issue: {result['issue']}")
                    print(f"   Preview: {result['text_preview']}")
                    print()
                
                # Show quick analysis
                analysis = self.analyze_query_results(query, k=10)
                print(f"Quick Analysis: {analysis['total_results']} results, "
                      f"avg similarity: {analysis['avg_similarity']}")
                print(f"Top product category: {analysis['top_products'][0][0]}")
                print()
                
            except Exception as e:
                print(f"Error processing query: {e}")
                print()


def main():
    """Main demonstration function."""
    print("CrediTrust RAG Complaint System")
    print("===============================")
    
    try:
        # Initialize RAG system
        rag_system = RAGComplaintSystem()
        
        # Run demonstration
        rag_system.demonstrate_rag_capabilities()
        
        # Interactive mode
        choice = input("\nWould you like to try interactive search? (y/n): ").strip().lower()
        if choice in ['y', 'yes']:
            rag_system.interactive_search()
        
        print("\nRAG system demonstration completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have run the pipeline to create the vector store.")
        print("Run: python src/simple_embedding_pipeline.py")


if __name__ == "__main__":
    main()