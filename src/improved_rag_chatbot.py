"""
Improved CrediTrust RAG Chatbot Implementation
Uses the Professional Retriever for better performance and reliability.
"""

import sys
import os
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path
from datetime import datetime

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from retriever import ProfessionalRetriever
from rag_prompt_system import CrediTrustRAGPromptSystem, RAGResponseProcessor

logger = logging.getLogger(__name__)

class ImprovedCrediTrustRAGChatbot:
    """
    Enhanced RAG chatbot using the Professional Retriever.
    Provides better performance, error handling, and analytics.
    """
    
    def __init__(
        self, 
        vector_store_path: str = "vector_store",
        prompt_version: str = "1.0",
        similarity_threshold: float = 0.15,
        max_context_length: int = 4000
    ):
        """
        Initialize the enhanced RAG chatbot system.
        
        Args:
            vector_store_path: Path to saved vector store
            prompt_version: Version of prompt templates to use
            similarity_threshold: Minimum similarity for relevance
            max_context_length: Maximum context length for LLM
        """
        self.vector_store_path = Path(vector_store_path)
        
        # Initialize components with professional retriever
        self.retriever = ProfessionalRetriever(
            vector_store_path=vector_store_path,
            similarity_threshold=similarity_threshold,
            max_context_length=max_context_length
        )
        
        self.prompt_system = CrediTrustRAGPromptSystem(version=prompt_version)
        self.response_processor = RAGResponseProcessor()
        
        # Conversation tracking
        self.conversation_history = []
        self.session_stats = {
            "queries_processed": 0,
            "successful_responses": 0,
            "start_time": datetime.now(),
            "total_context_used": 0
        }
        
        # Validate system setup
        self._validate_system()
        
    def _validate_system(self):
        """Validate that all system components are properly loaded."""
        try:
            validation = self.retriever.validate_setup()
            
            if not validation["all_components_valid"]:
                missing = [k for k, v in validation.items() if not v and k != "all_components_valid"]
                raise RuntimeError(f"System validation failed. Missing: {missing}")
            
            logger.info("✅ Enhanced RAG chatbot system validated successfully")
            
        except Exception as e:
            logger.error(f"System validation failed: {e}")
            raise
    def search_complaints(
        self, 
        query: str, 
        k: int = 5,
        use_transformer: bool = True
    ) -> List[Dict]:
        """
        Search for relevant complaints using the professional retriever.
        
        Args:
            query: Search query
            k: Number of results to return
            use_transformer: Whether to use transformer embeddings
            
        Returns:
            List of relevant complaint information with enhanced metadata
        """
        try:
            # Use professional retriever
            results = self.retriever.retrieve(
                user_question=query,
                k=k,
                use_transformer=use_transformer
            )
            
            # Convert to expected format for compatibility
            formatted_results = []
            for result in results:
                formatted_result = {
                    'text': result.text,
                    'similarity': result.similarity_score,
                    'product': result.metadata.get('product', 'Unknown'),
                    'company': result.metadata.get('company', 'Unknown'),
                    'state': result.metadata.get('state', 'Unknown'),
                    'issue': result.metadata.get('issue', 'Unknown'),
                    'complaint_id': result.source_id,
                    'metadata': result.metadata,
                    'retrieval_result': result  # Keep original for advanced features
                }
                formatted_results.append(formatted_result)
            
            logger.info(f"Professional retriever found {len(formatted_results)} relevant complaints")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error in professional complaint search: {e}")
            return []
    
    def generate_response(
        self, 
        query: str, 
        prompt_type: str = "primary_analyst",
        max_context: int = 5,
        use_transformer: bool = True
    ) -> Dict[str, any]:
        """
        Generate enhanced RAG response using professional retriever.
        
        Args:
            query: User's question
            prompt_type: Type of analysis prompt to use
            max_context: Maximum number of context chunks
            use_transformer: Whether to use transformer embeddings
            
        Returns:
            Complete response with enhanced metadata and validation
        """
        self.session_stats["queries_processed"] += 1
        
        try:
            # Search for relevant context using professional retriever
            context_results = self.search_complaints(
                query=query, 
                k=max_context,
                use_transformer=use_transformer
            )
            
            if not context_results:
                return self._generate_no_context_response(query, prompt_type)
            
            # Generate context string using professional retriever
            retrieval_results = [r['retrieval_result'] for r in context_results]
            context_string = self.retriever.get_context_string(
                retrieval_results, 
                include_metadata=True
            )
            
            # Generate prompt using the prompt system
            full_prompt = self.prompt_system.generate_prompt(
                query=query,
                context=context_results,
                prompt_type=prompt_type
            )
            
            # For this demo, we'll simulate LLM response
            # In production, this would call your actual LLM
            llm_response = self._simulate_llm_response(query, context_results, prompt_type)
            
            # Process and validate response
            processed_response = self.response_processor.process_response(
                raw_response=llm_response,
                user_question=query,
                context_data=context_results,
                prompt_type=prompt_type
            )
            
            # Add enhanced metadata
            processed_response.update({
                'retrieval_stats': self.retriever.get_retrieval_stats(),
                'context_quality': self._assess_context_quality(context_results),
                'session_id': id(self),
                'query_timestamp': datetime.now().isoformat(),
                'system_version': 'enhanced_v1.0'
            })
            
            # Update session statistics
            self.session_stats["successful_responses"] += 1
            self.session_stats["total_context_used"] += len(context_results)
            
            # Add to conversation history
            self.conversation_history.append({
                'query': query,
                'response': processed_response,
                'timestamp': datetime.now(),
                'prompt_type': prompt_type
            })
            
            logger.info(f"Generated enhanced response for query: {query[:50]}...")
            return processed_response
            
        except Exception as e:
            logger.error(f"Error generating enhanced response: {e}")
            return self._generate_error_response(query, str(e))
    def _simulate_llm_response(
        self, 
        query: str, 
        context_results: List[Dict], 
        prompt_type: str
    ) -> str:
        """
        Simulate LLM response based on context and prompt type.
        In production, replace with actual LLM API call.
        """
        
        # Extract key information from context
        products = list(set([r['product'] for r in context_results]))
        companies = list(set([r['company'] for r in context_results]))
        issues = list(set([r['issue'] for r in context_results]))
        
        # Generate response based on prompt type
        if prompt_type == "executive_summary":
            response = f"""Based on analysis of {len(context_results)} relevant complaints, here are the key findings:

**Executive Summary:**
Our complaint data reveals significant patterns in {', '.join(products)} across {len(companies)} financial institutions. 

**Key Issues Identified:**
{chr(10).join([f'• {issue}' for issue in issues[:3]])}

**Affected Institutions:**
{', '.join(companies[:3])}

**Recommendations:**
1. Immediate review of {products[0]} processes
2. Enhanced customer communication protocols
3. Proactive monitoring of similar complaint patterns

**Risk Assessment:** Medium - requires management attention and process improvements."""

        elif prompt_type == "trend_analyst":
            response = f"""**Trend Analysis Results:**

Analyzing {len(context_results)} complaints reveals emerging patterns in {query.lower()}.

**Pattern Identification:**
• Primary trend: Issues concentrated in {products[0]} category
• Geographic distribution: Multiple states affected
• Company involvement: {len(companies)} institutions showing similar patterns

**Trend Indicators:**
• Complaint frequency: Consistent pattern detected
• Issue severity: Moderate to high impact on customers
• Resolution complexity: Requires systematic approach

**Predictive Insights:**
Based on current data, we anticipate continued issues in this area without intervention."""

        elif prompt_type == "compliance_analyst":
            response = f"""**Compliance Risk Assessment:**

**Regulatory Exposure Analysis:**
Based on {len(context_results)} complaints in {', '.join(products)}, potential compliance concerns identified.

**Risk Factors:**
• Consumer protection regulations may apply
• Fair lending practices require review
• Disclosure requirements assessment needed

**Compliance Recommendations:**
1. Legal review of current practices
2. Policy alignment with regulations
3. Enhanced documentation procedures
4. Staff training on compliance requirements

**Risk Level:** Moderate - proactive compliance review recommended."""

        else:  # primary_analyst
            response = f"""**Financial Complaint Analysis:**

**Data Overview:**
Analyzed {len(context_results)} relevant complaints related to your inquiry about {query.lower()}.

**Key Findings:**
• Product categories affected: {', '.join(products)}
• Primary companies involved: {', '.join(companies[:3])}
• Common issues: {', '.join(issues[:3])}

**Analysis Summary:**
The data shows consistent patterns in customer complaints, particularly around {issues[0] if issues else 'service quality'}. 

**Recommendations:**
1. Process improvement in identified areas
2. Enhanced customer communication
3. Proactive issue resolution protocols

**Next Steps:**
Consider deeper analysis of specific complaint categories and implementation of targeted improvements."""
        
        return response
    
    def _assess_context_quality(self, context_results: List[Dict]) -> Dict:
        """Assess the quality of retrieved context."""
        if not context_results:
            return {"quality_score": 0.0, "assessment": "No context available"}
        
        avg_similarity = sum(r['similarity'] for r in context_results) / len(context_results)
        diversity_score = len(set(r['product'] for r in context_results)) / len(context_results)
        
        quality_score = (avg_similarity + diversity_score) / 2
        
        return {
            "quality_score": quality_score,
            "average_similarity": avg_similarity,
            "diversity_score": diversity_score,
            "context_count": len(context_results),
            "assessment": "High" if quality_score > 0.7 else "Medium" if quality_score > 0.4 else "Low"
        }
    
    def _generate_no_context_response(self, query: str, prompt_type: str) -> Dict:
        """Generate response when no relevant context is found."""
        return {
            'response_text': f"I couldn't find specific complaint data related to '{query}'. This might indicate either a data gap or that this particular issue hasn't been frequently reported. I recommend checking with additional data sources or refining the search terms.",
            'confidence_score': 0.1,
            'context_count': 0,
            'source_references': [],
            'validation_results': {
                'is_valid': True,
                'quality_score': 0.3,
                'issues': ['No relevant context found']
            },
            'metadata': {
                'response_type': 'no_context',
                'prompt_type': prompt_type,
                'query': query
            }
        }
    
    def _generate_error_response(self, query: str, error: str) -> Dict:
        """Generate response when an error occurs."""
        return {
            'response_text': f"I encountered an issue while processing your query '{query}'. Please try rephrasing your question or contact support if the problem persists.",
            'confidence_score': 0.0,
            'context_count': 0,
            'source_references': [],
            'validation_results': {
                'is_valid': False,
                'quality_score': 0.0,
                'issues': [f'System error: {error}']
            },
            'metadata': {
                'response_type': 'error',
                'error_details': error,
                'query': query
            }
        }
    def get_session_stats(self) -> Dict:
        """Get comprehensive session statistics."""
        retrieval_stats = self.retriever.get_retrieval_stats()
        
        session_duration = datetime.now() - self.session_stats["start_time"]
        
        return {
            **self.session_stats,
            'session_duration_minutes': session_duration.total_seconds() / 60,
            'success_rate': (
                self.session_stats["successful_responses"] / 
                max(self.session_stats["queries_processed"], 1)
            ),
            'average_context_per_query': (
                self.session_stats["total_context_used"] / 
                max(self.session_stats["queries_processed"], 1)
            ),
            'retrieval_performance': retrieval_stats
        }
    
    def chat_interface(self):
        """Interactive chat interface with enhanced features."""
        print("\n🏦 Enhanced CrediTrust RAG Financial Analyst")
        print("=" * 60)
        print("Available commands:")
        print("  • /primary_analyst <question> - Standard financial analysis")
        print("  • /trend_analyst <question> - Trend identification")
        print("  • /compliance_analyst <question> - Compliance assessment")
        print("  • /executive_summary <question> - Executive briefing")
        print("  • /stats - View system statistics")
        print("  • /history - View conversation history")
        print("  • /help - Show this help message")
        print("  • /quit - Exit the system")
        print("=" * 60)
        
        while True:
            try:
                user_input = input("\n💬 Your question: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['/quit', 'quit', 'exit']:
                    print("👋 Thank you for using CrediTrust RAG Analyst!")
                    break
                
                elif user_input.lower() in ['/help', 'help']:
                    print("\n📋 Available Commands:")
                    print("  • Ask any question about financial complaints")
                    print("  • Use /[analyst_type] <question> for specific analysis")
                    print("  • Use /stats to see performance metrics")
                    print("  • Use /history to see conversation history")
                    continue
                
                elif user_input.lower() in ['/stats', 'stats']:
                    stats = self.get_session_stats()
                    print(f"\n📊 Session Statistics:")
                    print(f"  • Queries Processed: {stats['queries_processed']}")
                    print(f"  • Success Rate: {stats['success_rate']:.1%}")
                    print(f"  • Session Duration: {stats['session_duration_minutes']:.1f} minutes")
                    print(f"  • Average Context per Query: {stats['average_context_per_query']:.1f}")
                    print(f"  • Retrieval Success Rate: {stats['retrieval_performance']['success_rate']:.1%}")
                    continue
                
                elif user_input.lower() in ['/history', 'history']:
                    if self.conversation_history:
                        print(f"\n📚 Conversation History ({len(self.conversation_history)} entries):")
                        for i, entry in enumerate(self.conversation_history[-5:], 1):  # Show last 5
                            print(f"  {i}. [{entry['prompt_type']}] {entry['query'][:50]}...")
                    else:
                        print("\n📚 No conversation history yet.")
                    continue
                
                # Handle prompt type commands
                prompt_type = "primary_analyst"
                question = user_input
                
                if user_input.startswith('/'):
                    parts = user_input.split(' ', 1)
                    if len(parts) == 2:
                        command = parts[0][1:]  # Remove the '/'
                        question = parts[1]
                        
                        if command in ['primary_analyst', 'trend_analyst', 'compliance_analyst', 'executive_summary']:
                            prompt_type = command
                        else:
                            print(f"❌ Unknown command: {command}")
                            continue
                    else:
                        print("❌ Please provide a question after the command.")
                        continue
                
                # Generate response
                print(f"🔍 Analyzing with {prompt_type.replace('_', ' ').title()}...")
                
                response = self.generate_response(
                    query=question,
                    prompt_type=prompt_type
                )
                
                # Display response
                print(f"\n🤖 **Analysis Results:**")
                print("-" * 50)
                print(response['response_text'])
                
                print(f"\n📊 **Response Metrics:**")
                print(f"  • Confidence: {response['confidence_score']:.2f}/1.0")
                print(f"  • Context Sources: {response['context_count']}")
                print(f"  • Context Quality: {response.get('context_quality', {}).get('assessment', 'Unknown')}")
                
                if response.get('source_references'):
                    print(f"\n📚 **Sources:** {len(response['source_references'])} complaints analyzed")
                
            except KeyboardInterrupt:
                print("\n\n👋 Session interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                logger.exception("Chat interface error")


def main():
    """Test the enhanced RAG chatbot."""
    try:
        print("🚀 Initializing Enhanced CrediTrust RAG Chatbot...")
        
        chatbot = ImprovedCrediTrustRAGChatbot()
        
        print("✅ System initialized successfully!")
        
        # Quick test
        test_query = "What are the main credit card billing issues?"
        print(f"\n🧪 Testing with query: {test_query}")
        
        response = chatbot.generate_response(test_query)
        
        print(f"\n🤖 Response Preview:")
        print(response['response_text'][:200] + "...")
        print(f"\n📊 Confidence: {response['confidence_score']:.2f}")
        print(f"📊 Context Sources: {response['context_count']}")
        
        # Show session stats
        stats = chatbot.get_session_stats()
        print(f"\n📈 System Performance:")
        print(f"  • Retrieval Success Rate: {stats['retrieval_performance']['success_rate']:.1%}")
        print(f"  • Average Similarity: {stats['retrieval_performance']['average_similarity']:.3f}")
        
        print("\n✅ Enhanced RAG chatbot is ready for use!")
        
        # Offer interactive mode
        choice = input("\n🎮 Start interactive chat? (y/n): ").strip().lower()
        if choice in ['y', 'yes']:
            chatbot.chat_interface()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        logger.exception("Main execution error")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()