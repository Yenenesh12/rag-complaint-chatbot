"""
CrediTrust RAG Chatbot Implementation
Integrates vector store, prompt system, and response generation.
"""

import sys
import os
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from simple_embedding_pipeline import SimpleEmbeddingPipeline, SimpleVectorStore
from rag_prompt_system import CrediTrustRAGPromptSystem, RAGResponseProcessor

logger = logging.getLogger(__name__)

class CrediTrustRAGChatbot:
    """
    Complete RAG chatbot for CrediTrust Financial complaint analysis.
    Integrates vector search, prompt generation, and response processing.
    """
    
    def __init__(
        self, 
        vector_store_path: str = "vector_store",
        prompt_version: str = "1.0"
    ):
        """
        Initialize the RAG chatbot system.
        
        Args:
            vector_store_path: Path to saved vector store
            prompt_version: Version of prompt templates to use
        """
        self.vector_store_path = Path(vector_store_path)
        self.vector_store = None
        self.vectorizer = None
        self.chunks_df = None
        
        # Initialize RAG components
        self.prompt_system = CrediTrustRAGPromptSystem(version=prompt_version)
        self.response_processor = RAGResponseProcessor()
        
        # Load system components
        self._load_system()
        
        # Conversation history
        self.conversation_history = []
        
    def _load_system(self):
        """Load vector store and associated components."""
        try:
            logger.info("Loading RAG chatbot components...")
            
            # Load vector store
            self.vector_store = SimpleVectorStore.load(self.vector_store_path)
            
            # Load TF-IDF vectorizer
            import pickle
            vectorizer_path = self.vector_store_path / "tfidf_vectorizer.pkl"
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            # Load chunks data for full text retrieval
            import pandas as pd
            self.chunks_df = pd.read_csv("dataprocessed/text_chunks.csv")
            
            logger.info(f"✓ Loaded vector store with {len(self.vector_store.embeddings)} embeddings")
            logger.info(f"✓ Loaded {len(self.chunks_df)} text chunks")
            
        except Exception as e:
            logger.error(f"Failed to load RAG system: {e}")
            raise
    
    def search_complaints(
        self, 
        query: str, 
        k: int = 5,
        similarity_threshold: float = 0.1
    ) -> List[Dict]:
        """
        Search for relevant complaints based on query.
        
        Args:
            query: Search query
            k: Number of results to return
            similarity_threshold: Minimum similarity score
            
        Returns:
            List of relevant complaint information with metadata
        """
        try:
            # Transform query to embedding
            query_embedding = self.vectorizer.transform([query])
            
            # Search vector store
            similarities, metadata_list = self.vector_store.search(query_embedding[0], k=k)
            
            # Filter by similarity threshold
            filtered_results = []
            for similarity, metadata in zip(similarities, metadata_list):
                if similarity >= similarity_threshold:
                    # Enrich with full text from chunks dataframe
                    chunk_idx = metadata.get('original_index', -1)
                    if 0 <= chunk_idx < len(self.chunks_df):
                        full_text = self.chunks_df.iloc[chunk_idx]['text']
                    else:
                        full_text = "Text not available"
                    
                    result = {
                        'text': full_text,
                        'similarity': float(similarity),
                        'product': metadata.get('product', 'Unknown'),
                        'company': metadata.get('company', 'Unknown'),
                        'state': metadata.get('state', 'Unknown'),
                        'issue': metadata.get('issue', 'Unknown'),
                        'complaint_id': metadata.get('complaint_id', f'COMP-{chunk_idx}'),
                        'original_index': chunk_idx
                    }
                    filtered_results.append(result)
            
            logger.info(f"Found {len(filtered_results)} relevant complaints for query: {query[:50]}...")
            return filtered_results
            
        except Exception as e:
            logger.error(f"Error searching complaints: {e}")
            return []
    
    def generate_response(
        self, 
        query: str, 
        prompt_type: str = "primary_analyst",
        max_context: int = 5
    ) -> Dict[str, any]:
        """
        Generate complete RAG response for user query.
        
        Args:
            query: User's question
            prompt_type: Type of analysis prompt to use
            max_context: Maximum number of context chunks
            
        Returns:
            Complete response with metadata and validation
        """
        try:
            # Search for relevant context
            context_chunks = self.search_complaints(query, k=max_context)
            
            # Generate prompt
            prompt = self.prompt_system.generate_prompt(query, context_chunks, prompt_type)
            
            # Simulate LLM response (in production, replace with actual LLM call)
            llm_response = self._simulate_llm_response(query, context_chunks)
            
            # Validate response
            validation_results = self.prompt_system.validate_response(llm_response, context_chunks)
            
            # Process response
            processed_response = self.response_processor.process_response(
                llm_response, context_chunks, query, validation_results
            )
            
            # Add to conversation history
            self.conversation_history.append({
                "query": query,
                "response": processed_response,
                "timestamp": processed_response["timestamp"]
            })
            
            # Add prompt for debugging/monitoring
            processed_response["generated_prompt"] = prompt
            processed_response["prompt_type"] = prompt_type
            
            return processed_response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {
                "response_text": "I apologize, but I encountered an error processing your request. Please try again or contact technical support.",
                "confidence_score": 0.0,
                "source_references": [],
                "is_error": True,
                "error_message": str(e)
            }
    
    def _simulate_llm_response(self, query: str, context: List[Dict]) -> str:
        """
        Simulate LLM response for demonstration.
        In production, replace with actual LLM API call.
        """
        if not context:
            return "Insufficient context to provide a reliable answer. No relevant complaint data found for this query."
        
        # Analyze context to generate realistic response
        products = list(set(chunk['product'] for chunk in context))
        companies = list(set(chunk['company'] for chunk in context))
        issues = list(set(chunk['issue'] for chunk in context))
        
        # Generate structured response based on context
        response_parts = []
        
        # Opening statement
        response_parts.append(f"Based on analysis of {len(context)} relevant complaint records, the following insights emerge:")
        
        # Product analysis
        if len(products) == 1:
            response_parts.append(f"\n**Product Focus**: This analysis centers on {products[0]} complaints.")
        else:
            response_parts.append(f"\n**Product Scope**: Analysis covers {', '.join(products)} complaints.")
        
        # Key findings
        response_parts.append(f"\n**Key Issues Identified**:")
        for i, issue in enumerate(issues[:3], 1):
            relevant_chunks = [c for c in context if c['issue'] == issue]
            response_parts.append(f"{i}. {issue}: {len(relevant_chunks)} complaint(s) identified")
        
        # Company analysis
        if companies:
            response_parts.append(f"\n**Companies Involved**: {', '.join(companies[:3])}")
        
        # Specific evidence
        if context:
            top_complaint = context[0]  # Highest similarity
            response_parts.append(f"\n**Evidence**: Complaint {top_complaint['complaint_id']} demonstrates: \"{top_complaint['text'][:100]}...\"")
        
        # Recommendations
        response_parts.append(f"\n**Recommendation**: Product teams should investigate {issues[0]} patterns for potential systemic improvements.")
        
        return " ".join(response_parts)
    
    def chat_interface(self):
        """Interactive chat interface for testing."""
        print("\n" + "="*60)
        print("CrediTrust RAG Financial Analyst Chatbot")
        print("="*60)
        print("Ask questions about customer complaints and financial products.")
        print("Type 'quit' to exit, 'history' to see conversation, 'stats' for system stats.")
        print("Available prompt types: primary_analyst, trend_analyst, compliance_analyst, executive_summary")
        print()
        
        while True:
            try:
                # Get user input
                user_input = input("\n💼 Your Question: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Thank you for using CrediTrust RAG Analyst. Goodbye!")
                    break
                
                if user_input.lower() == 'history':
                    self._show_conversation_history()
                    continue
                
                if user_input.lower() == 'stats':
                    self._show_system_stats()
                    continue
                
                if not user_input:
                    print("Please enter a valid question.")
                    continue
                
                # Check for prompt type specification
                prompt_type = "primary_analyst"
                if user_input.startswith("/"):
                    parts = user_input.split(" ", 1)
                    if len(parts) == 2:
                        specified_type = parts[0][1:]  # Remove /
                        if specified_type in self.prompt_system.prompt_templates:
                            prompt_type = specified_type
                            user_input = parts[1]
                
                print(f"\n🔍 Analyzing complaint data...")
                
                # Generate response
                response = self.generate_response(user_input, prompt_type)
                
                # Display response
                self._display_response(response)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
    
    def _display_response(self, response: Dict[str, any]):
        """Display formatted response to user."""
        print(f"\n📊 **Analysis Results**")
        print("-" * 50)
        
        # Main response
        print(response['response_text'])
        
        # Confidence and metadata
        print(f"\n📈 **Confidence Score**: {response['confidence_score']:.2f}")
        print(f"📋 **Context Used**: {response['context_count']} complaint records")
        
        # Source references
        if response.get('source_references'):
            print(f"\n📚 **Source References**:")
            for ref in response['source_references'][:3]:  # Show top 3
                print(f"  • {ref['complaint_id']} ({ref['product']}) - {ref['company']}")
        
        # Validation issues
        validation = response.get('validation_results', {})
        if validation.get('issues'):
            print(f"\n⚠️  **Quality Notes**: {', '.join(validation['issues'])}")
        
        # Product coverage
        products = response.get('metadata', {}).get('context_products', [])
        if products:
            print(f"\n🏦 **Product Categories**: {', '.join(products)}")
    
    def _show_conversation_history(self):
        """Display conversation history."""
        if not self.conversation_history:
            print("\n📝 No conversation history yet.")
            return
        
        print(f"\n📝 **Conversation History** ({len(self.conversation_history)} interactions)")
        print("-" * 60)
        
        for i, interaction in enumerate(self.conversation_history[-5:], 1):  # Show last 5
            query = interaction['query'][:50] + "..." if len(interaction['query']) > 50 else interaction['query']
            confidence = interaction['response']['confidence_score']
            print(f"{i}. Q: {query}")
            print(f"   Confidence: {confidence:.2f} | Context: {interaction['response']['context_count']} complaints")
    
    def _show_system_stats(self):
        """Display system statistics."""
        stats = self.response_processor.get_processing_stats()
        
        print(f"\n📊 **System Statistics**")
        print("-" * 40)
        print(f"Total Responses: {stats['total_responses']}")
        print(f"Validated Responses: {stats['validated_responses']}")
        print(f"Validation Rate: {stats['validation_rate']:.1%}")
        print(f"Insufficient Context Rate: {stats['insufficient_context_rate']:.1%}")
        print(f"Vector Store Size: {len(self.vector_store.embeddings):,} embeddings")
        print(f"Embedding Dimension: {self.vector_store.embedding_dim}")
    
    def batch_analyze(self, queries: List[str]) -> List[Dict[str, any]]:
        """
        Analyze multiple queries in batch for reporting.
        
        Args:
            queries: List of questions to analyze
            
        Returns:
            List of response dictionaries
        """
        results = []
        
        for query in queries:
            logger.info(f"Processing batch query: {query[:50]}...")
            response = self.generate_response(query)
            results.append(response)
        
        return results


def main():
    """Main execution for RAG chatbot."""
    try:
        # Initialize chatbot
        chatbot = CrediTrustRAGChatbot()
        
        # Run interactive interface
        chatbot.chat_interface()
        
    except Exception as e:
        print(f"Failed to initialize RAG chatbot: {e}")
        print("Make sure you have run the embedding pipeline first:")
        print("python src/simple_embedding_pipeline.py")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()