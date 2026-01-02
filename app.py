"""
CrediTrust RAG Chatbot - Main Application
Gradio interface for testing the RAG system with CFPB complaint data.
"""

import gradio as gr
import pandas as pd
import numpy as np
from pathlib import Path
import json
import logging
from typing import List, Tuple, Dict
import sys

# Add src to path
sys.path.append('src')

from embedding_pipeline import EmbeddingPipeline, FAISSVectorStore
from text_processing import TextChunker

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGChatbot:
    """
    RAG-powered chatbot for CFPB complaint analysis.
    """
    
    def __init__(self, vector_store_path: str = "vector_store"):
        """
        Initialize the RAG chatbot.
        
        Args:
            vector_store_path: Path to the saved vector store
        """
        self.vector_store_path = Path(vector_store_path)
        self.vector_store = None
        self.embedding_pipeline = None
        self.is_loaded = False
        
        # Load the system if vector store exists
        if self.vector_store_path.exists():
            self.load_system()
    
    def load_system(self):
        """Load the vector store and embedding pipeline."""
        try:
            logger.info("Loading RAG system...")
            
            # Load pipeline metadata
            metadata_path = self.vector_store_path / "pipeline_metadata.json"
            with open(metadata_path, 'r') as f:
                pipeline_metadata = json.load(f)
            
            # Initialize embedding pipeline
            self.embedding_pipeline = EmbeddingPipeline(
                model_name=pipeline_metadata['model_name'],
                device=pipeline_metadata['device'],
                batch_size=pipeline_metadata['batch_size']
            )
            
            # Load vector store
            self.vector_store = FAISSVectorStore.load(self.vector_store_path)
            
            self.is_loaded = True
            logger.info("RAG system loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading RAG system: {e}")
            self.is_loaded = False
    
    def search_complaints(
        self, 
        query: str, 
        k: int = 5,
        product_filter: str = None
    ) -> List[Dict]:
        """
        Search for relevant complaint chunks.
        
        Args:
            query: Search query
            k: Number of results to return
            product_filter: Optional product category filter
            
        Returns:
            List of relevant complaint chunks with metadata
        """
        if not self.is_loaded:
            return [{"error": "RAG system not loaded. Please run the embedding pipeline first."}]
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_pipeline.embedding_generator.generate_embeddings([query])
            
            # Search vector store
            similarities, results = self.vector_store.search(query_embedding[0], k=k*2)  # Get more for filtering
            
            # Filter by product if specified
            if product_filter and product_filter != "All":
                filtered_results = []
                filtered_similarities = []
                
                for sim, result in zip(similarities, results):
                    if result.get('product') == product_filter:
                        filtered_results.append(result)
                        filtered_similarities.append(sim)
                        
                        if len(filtered_results) >= k:
                            break
                
                results = filtered_results[:k]
                similarities = filtered_similarities[:k]
            else:
                results = results[:k]
                similarities = similarities[:k]
            
            # Format results
            formatted_results = []
            for sim, result in zip(similarities, results):
                formatted_result = {
                    'similarity': float(sim),
                    'product': result.get('product', 'Unknown'),
                    'complaint_id': result.get('complaint_id', 'N/A'),
                    'chunk_text': result.get('text', 'No text available')[:500] + "..." if len(result.get('text', '')) > 500 else result.get('text', ''),
                    'company': result.get('company', 'N/A'),
                    'issue': result.get('issue', 'N/A'),
                    'state': result.get('state', 'N/A'),
                    'date_received': result.get('date_received', 'N/A')
                }
                formatted_results.append(formatted_result)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching complaints: {e}")
            return [{"error": f"Search error: {str(e)}"}]
    
    def generate_insights(self, query: str, search_results: List[Dict]) -> str:
        """
        Generate insights based on search results.
        
        Args:
            query: Original query
            search_results: Search results from vector store
            
        Returns:
            Generated insights text
        """
        if not search_results or 'error' in search_results[0]:
            return "Unable to generate insights due to search errors."
        
        # Extract key information
        products = [r['product'] for r in search_results]
        issues = [r['issue'] for r in search_results if r['issue'] != 'N/A']
        companies = [r['company'] for r in search_results if r['company'] != 'N/A']
        
        # Generate basic insights
        insights = f"## Insights for Query: '{query}'\n\n"
        
        # Product distribution
        product_counts = pd.Series(products).value_counts()
        insights += f"**Product Distribution:**\n"
        for product, count in product_counts.items():
            insights += f"- {product}: {count} complaints\n"
        
        # Common issues
        if issues:
            issue_counts = pd.Series(issues).value_counts().head(3)
            insights += f"\n**Most Common Issues:**\n"
            for issue, count in issue_counts.items():
                insights += f"- {issue}: {count} occurrences\n"
        
        # Top companies
        if companies:
            company_counts = pd.Series(companies).value_counts().head(3)
            insights += f"\n**Most Mentioned Companies:**\n"
            for company, count in company_counts.items():
                insights += f"- {company}: {count} complaints\n"
        
        # Similarity scores
        avg_similarity = np.mean([r['similarity'] for r in search_results])
        insights += f"\n**Search Quality:**\n"
        insights += f"- Average similarity score: {avg_similarity:.3f}\n"
        insights += f"- Number of results: {len(search_results)}\n"
        
        return insights


def create_gradio_interface():
    """Create and configure the Gradio interface."""
    
    # Initialize chatbot
    chatbot = RAGChatbot()
    
    # Product categories for filtering
    product_categories = [
        "All",
        "Credit Cards", 
        "Personal Loans", 
        "Savings Accounts", 
        "Money Transfers", 
        "Buy Now Pay Later"
    ]
    
    def search_and_analyze(query: str, product_filter: str, num_results: int):
        """Main function for search and analysis."""
        if not query.strip():
            return "Please enter a search query.", "", ""
        
        # Search for relevant complaints
        results = chatbot.search_complaints(query, k=num_results, product_filter=product_filter)
        
        if not results or 'error' in results[0]:
            error_msg = results[0].get('error', 'Unknown error') if results else 'No results found'
            return f"Error: {error_msg}", "", ""
        
        # Format search results
        results_text = f"## Search Results for: '{query}'\n\n"
        
        for i, result in enumerate(results, 1):
            results_text += f"### Result {i} (Similarity: {result['similarity']:.3f})\n"
            results_text += f"**Product:** {result['product']}\n"
            results_text += f"**Company:** {result['company']}\n"
            results_text += f"**Issue:** {result['issue']}\n"
            results_text += f"**State:** {result['state']}\n"
            results_text += f"**Date:** {result['date_received']}\n"
            results_text += f"**Complaint ID:** {result['complaint_id']}\n\n"
            results_text += f"**Text:** {result['chunk_text']}\n\n"
            results_text += "---\n\n"
        
        # Generate insights
        insights = chatbot.generate_insights(query, results)
        
        # System status
        status = f"✅ System Status: {'Loaded' if chatbot.is_loaded else 'Not Loaded'}\n"
        status += f"📊 Vector Store: {chatbot.vector_store.index.ntotal if chatbot.vector_store else 0} embeddings\n"
        status += f"🔍 Query processed successfully"
        
        return results_text, insights, status
    
    # Create Gradio interface
    with gr.Blocks(title="CrediTrust RAG Chatbot", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🏦 CrediTrust RAG Chatbot
        
        **Intelligent Customer Complaint Analysis System**
        
        This RAG-powered chatbot helps analyze CFPB customer complaints across five financial products:
        Credit Cards, Personal Loans, Savings Accounts, Money Transfers, and Buy Now Pay Later (BNPL).
        
        Enter your query below to find relevant complaints and generate insights.
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(
                    label="Search Query",
                    placeholder="e.g., 'credit card billing errors', 'loan approval issues', 'unauthorized charges'",
                    lines=2
                )
                
                with gr.Row():
                    product_filter = gr.Dropdown(
                        choices=product_categories,
                        value="All",
                        label="Product Filter"
                    )
                    
                    num_results = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="Number of Results"
                    )
                
                search_btn = gr.Button("🔍 Search Complaints", variant="primary")
                
            with gr.Column(scale=1):
                status_output = gr.Textbox(
                    label="System Status",
                    lines=4,
                    interactive=False
                )
        
        with gr.Row():
            with gr.Column():
                results_output = gr.Markdown(
                    label="Search Results",
                    value="Enter a query and click 'Search Complaints' to see results."
                )
            
            with gr.Column():
                insights_output = gr.Markdown(
                    label="Generated Insights",
                    value="Insights will appear here after searching."
                )
        
        # Example queries
        gr.Markdown("""
        ### 💡 Example Queries:
        - "credit card unauthorized charges"
        - "personal loan application denied"
        - "savings account fees"
        - "money transfer failed"
        - "buy now pay later payment issues"
        - "billing disputes and errors"
        - "customer service problems"
        """)
        
        # Connect the search function
        search_btn.click(
            fn=search_and_analyze,
            inputs=[query_input, product_filter, num_results],
            outputs=[results_output, insights_output, status_output]
        )
        
        # Auto-search on Enter
        query_input.submit(
            fn=search_and_analyze,
            inputs=[query_input, product_filter, num_results],
            outputs=[results_output, insights_output, status_output]
        )
    
    return demo


def main():
    """Main application entry point."""
    logger.info("Starting CrediTrust RAG Chatbot...")
    
    # Create and launch Gradio interface
    demo = create_gradio_interface()
    
    # Launch with configuration
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True,
        show_error=True
    )


if __name__ == "__main__":
    main()