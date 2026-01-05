"""
Professional CrediTrust RAG System - Interactive Web Interface
Enterprise-grade Gradio interface with comprehensive features and professional design.
"""

import gradio as gr
import sys
import logging
from typing import List, Tuple, Dict, Optional
import time
from pathlib import Path
import json

# Add src to path for imports
sys.path.append('src')

from rag_pipeline import CrediTrustRAGPipeline, RAGResponse, RAGConfig
from generator import GenerationConfig

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProfessionalRAGInterface:
    """
    Professional web interface for the CrediTrust RAG system.
    
    Features:
    - Interactive chat interface
    - Source display and transparency
    - Quality metrics and confidence scores
    - Performance monitoring
    - Professional styling and UX
    """
    
    def __init__(self):
        """Initialize the professional RAG interface."""
        self.pipeline = None
        self.conversation_history = []
        self.session_stats = {
            "queries_processed": 0,
            "average_response_time": 0.0,
            "average_quality": 0.0
        }
        
        # Initialize RAG pipeline
        self._initialize_pipeline()
    
    def _initialize_pipeline(self) -> None:
        """Initialize the RAG pipeline with error handling."""
        try:
            logger.info("Initializing CrediTrust RAG Pipeline...")
            
            # Configure pipeline for web interface
            config = RAGConfig(
                similarity_threshold=0.15,
                max_context_chunks=5,
                generation_config=GenerationConfig(
                    max_tokens=500,
                    temperature=0.1
                )
            )
            
            self.pipeline = CrediTrustRAGPipeline(config)
            logger.info("✅ RAG Pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {e}")
            self.pipeline = None
    
    def process_query(
        self, 
        question: str, 
        conversation_history: List[Tuple[str, str]]
    ) -> Tuple[str, List[Tuple[str, str]], str, str, str]:
        """
        Process user query and return formatted response.
        
        Args:
            question: User's question
            conversation_history: Previous conversation
            
        Returns:
            Tuple of (empty_string, updated_history, sources, metrics, status)
        """
        if not self.pipeline:
            error_msg = "❌ RAG system not available. Please check system status."
            updated_history = conversation_history + [(question, error_msg)]
            return "", updated_history, "", "", "System Error"
        
        if not question.strip():
            return "", conversation_history, "", "", "Please enter a question"
        
        try:
            # Process query through RAG pipeline
            start_time = time.time()
            rag_response = self.pipeline.process_query(question)
            processing_time = time.time() - start_time
            
            # Format response
            formatted_response = self._format_response(rag_response)
            
            # Update conversation history
            updated_history = conversation_history + [(question, formatted_response)]
            
            # Format sources
            sources_display = self._format_sources(rag_response)
            
            # Format metrics
            metrics_display = self._format_metrics(rag_response, processing_time)
            
            # Update session statistics
            self._update_session_stats(rag_response, processing_time)
            
            # Status
            status = f"✅ Query processed successfully in {processing_time:.2f}s"
            
            return "", updated_history, sources_display, metrics_display, status
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            error_msg = f"❌ Error processing your question: {str(e)}"
            updated_history = conversation_history + [(question, error_msg)]
            return "", updated_history, "", "", f"Error: {str(e)}"
    
    def _format_response(self, rag_response: RAGResponse) -> str:
        """Format the RAG response for display."""
        response = f"**🤖 CrediTrust Financial Analyst**\n\n"
        response += rag_response.answer
        
        # Add confidence indicator
        confidence = rag_response.confidence_score
        if confidence >= 0.8:
            confidence_icon = "🟢"
            confidence_text = "High Confidence"
        elif confidence >= 0.6:
            confidence_icon = "🟡"
            confidence_text = "Medium Confidence"
        else:
            confidence_icon = "🔴"
            confidence_text = "Low Confidence"
        
        response += f"\n\n{confidence_icon} **{confidence_text}** (Score: {confidence:.2f})"
        
        return response
    
    def _format_sources(self, rag_response: RAGResponse) -> str:
        """Format source information for display."""
        if not rag_response.retrieved_chunks:
            return "**📚 Sources**\n\nNo sources retrieved for this query."
        
        sources_text = f"**📚 Sources ({len(rag_response.retrieved_chunks)} complaints analyzed)**\n\n"
        
        for i, chunk in enumerate(rag_response.retrieved_chunks, 1):
            # Extract metadata
            product = chunk.metadata.get('product', 'Unknown Product')
            company = chunk.metadata.get('company', 'Unknown Company')
            similarity = chunk.similarity_score
            
            sources_text += f"**Source {i}** (Relevance: {similarity:.3f})\n"
            sources_text += f"• **Product:** {product}\n"
            sources_text += f"• **Company:** {company}\n"
            sources_text += f"• **ID:** {chunk.source_id}\n"
            
            # Show excerpt
            excerpt = chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
            sources_text += f"• **Excerpt:** {excerpt}\n\n"
            sources_text += "---\n\n"
        
        return sources_text
    
    def _format_metrics(self, rag_response: RAGResponse, processing_time: float) -> str:
        """Format performance metrics for display."""
        metrics = f"**📊 Response Metrics**\n\n"
        
        # Core metrics
        metrics += f"• **Overall Quality:** {rag_response.overall_quality:.2f}/1.0\n"
        metrics += f"• **Confidence Score:** {rag_response.confidence_score:.2f}/1.0\n"
        metrics += f"• **Processing Time:** {processing_time:.2f}s\n"
        metrics += f"• **Sources Used:** {len(rag_response.sources_used)}\n"
        
        # Breakdown
        metrics += f"\n**🔍 Performance Breakdown**\n"
        metrics += f"• **Retrieval Time:** {rag_response.retrieval_time:.2f}s\n"
        metrics += f"• **Generation Time:** {rag_response.generation_time:.2f}s\n"
        metrics += f"• **Retrieval Quality:** {rag_response.retrieval_quality:.2f}\n"
        metrics += f"• **Generation Quality:** {rag_response.generation_quality:.2f}\n"
        
        # Safety indicators
        safety_flags = rag_response.metadata.get('safety_flags', [])
        if safety_flags:
            metrics += f"\n**⚠️ Safety Flags:** {', '.join(safety_flags)}\n"
        else:
            metrics += f"\n**✅ Safety Check:** Passed\n"
        
        return metrics
    
    def _update_session_stats(self, rag_response: RAGResponse, processing_time: float) -> None:
        """Update session statistics."""
        self.session_stats["queries_processed"] += 1
        
        # Update averages
        n = self.session_stats["queries_processed"]
        
        # Average response time
        current_avg_time = self.session_stats["average_response_time"]
        self.session_stats["average_response_time"] = (
            (current_avg_time * (n - 1) + processing_time) / n
        )
        
        # Average quality
        current_avg_quality = self.session_stats["average_quality"]
        self.session_stats["average_quality"] = (
            (current_avg_quality * (n - 1) + rag_response.overall_quality) / n
        )
    
    def get_session_stats(self) -> str:
        """Get formatted session statistics."""
        if self.session_stats["queries_processed"] == 0:
            return "**📈 Session Statistics**\n\nNo queries processed yet."
        
        stats = f"**📈 Session Statistics**\n\n"
        stats += f"• **Queries Processed:** {self.session_stats['queries_processed']}\n"
        stats += f"• **Average Response Time:** {self.session_stats['average_response_time']:.2f}s\n"
        stats += f"• **Average Quality:** {self.session_stats['average_quality']:.2f}/1.0\n"
        
        # Pipeline stats if available
        if self.pipeline:
            pipeline_stats = self.pipeline.get_pipeline_stats()
            stats += f"• **Success Rate:** {pipeline_stats['success_rate']:.1%}\n"
            stats += f"• **Total Pipeline Queries:** {pipeline_stats['total_queries']}\n"
        
        return stats
    
    def clear_conversation(self) -> Tuple[List, str, str, str]:
        """Clear conversation history and reset interface."""
        self.conversation_history = []
        return [], "", "", "Conversation cleared"
    
    def get_system_status(self) -> str:
        """Get comprehensive system status."""
        if not self.pipeline:
            return "❌ **System Status: OFFLINE**\n\nRAG pipeline not initialized."
        
        try:
            # Get pipeline statistics
            pipeline_stats = self.pipeline.get_pipeline_stats()
            
            status = "✅ **System Status: ONLINE**\n\n"
            status += f"**🔧 Pipeline Information:**\n"
            status += f"• Version: {self.pipeline.pipeline_version}\n"
            status += f"• Total Queries: {pipeline_stats['total_queries']}\n"
            status += f"• Success Rate: {pipeline_stats['success_rate']:.1%}\n"
            
            # Retrieval system status
            retrieval_stats = pipeline_stats.get('retrieval_stats', {})
            status += f"\n**🔍 Retrieval System:**\n"
            status += f"• Vector Store: Loaded\n"
            status += f"• Embeddings: {retrieval_stats.get('total_queries', 0)} processed\n"
            status += f"• Average Similarity: {retrieval_stats.get('average_similarity', 0):.3f}\n"
            
            # Generation system status
            generation_stats = pipeline_stats.get('generation_stats', {})
            status += f"\n**🤖 Generation System:**\n"
            status += f"• LLM: Available\n"
            status += f"• Responses Generated: {generation_stats.get('total_generations', 0)}\n"
            status += f"• Average Quality: {generation_stats.get('average_quality_score', 0):.2f}\n"
            
            return status
            
        except Exception as e:
            return f"⚠️ **System Status: PARTIAL**\n\nError getting status: {str(e)}"


def create_professional_interface():
    """Create the professional Gradio interface."""
    
    # Initialize the RAG interface
    rag_interface = ProfessionalRAGInterface()
    
    # Custom CSS for professional styling
    custom_css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .header-text {
        text-align: center;
        color: #2c3e50;
        margin-bottom: 20px;
    }
    .metric-box {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    .source-box {
        background-color: #e8f4f8;
        border-left: 4px solid #3498db;
        padding: 15px;
        margin: 10px 0;
    }
    """
    
    # Create the interface
    with gr.Blocks(
        title="CrediTrust RAG System", 
        theme=gr.themes.Soft(),
        css=custom_css
    ) as demo:
        
        # Header
        gr.Markdown("""
        <div class="header-text">
        
        # 🏦 CrediTrust RAG Financial Analyst
        
        **Professional AI-Powered Customer Complaint Analysis System**
        
        Ask questions about financial complaints across Credit Cards, Personal Loans, Savings Accounts, Money Transfers, and Buy Now Pay Later products. Get evidence-based insights with full source transparency.
        
        </div>
        """)
        
        with gr.Row():
            # Main chat interface
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="💬 Financial Analyst Chat",
                    height=500,
                    show_label=True,
                    container=True,
                    bubble_full_width=False
                )
                
                with gr.Row():
                    msg = gr.Textbox(
                        label="Your Question",
                        placeholder="Ask about billing issues, loan problems, unauthorized charges, fees, etc.",
                        lines=2,
                        scale=4
                    )
                    
                with gr.Row():
                    submit_btn = gr.Button("🔍 Ask Question", variant="primary", scale=1)
                    clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary", scale=1)
            
            # Information panels
            with gr.Column(scale=1):
                # System status
                status_display = gr.Textbox(
                    label="🔧 System Status",
                    lines=3,
                    interactive=False,
                    value="Initializing..."
                )
                
                # Session statistics
                stats_display = gr.Markdown(
                    label="📊 Session Stats",
                    value="No queries processed yet."
                )
                
                # Quick actions
                with gr.Row():
                    refresh_status_btn = gr.Button("🔄 Refresh Status", size="sm")
                    get_stats_btn = gr.Button("📈 Update Stats", size="sm")
        
        # Sources and metrics section
        with gr.Row():
            with gr.Column():
                sources_display = gr.Markdown(
                    label="📚 Sources & Evidence",
                    value="Sources will appear here after asking a question.",
                    elem_classes=["source-box"]
                )
            
            with gr.Column():
                metrics_display = gr.Markdown(
                    label="📊 Response Metrics",
                    value="Metrics will appear here after asking a question.",
                    elem_classes=["metric-box"]
                )
        
        # Example queries section
        gr.Markdown("""
        ### 💡 Example Questions:
        
        **Credit Card Issues:**
        - "What are the main billing errors customers report with credit cards?"
        - "How do customers describe unauthorized charge experiences?"
        
        **Loan & Banking:**
        - "What problems do customers face with personal loan applications?"
        - "What savings account fees are customers complaining about?"
        
        **Trends & Analysis:**
        - "Are there emerging patterns in money transfer complaints?"
        - "What communication issues do customers report during dispute resolution?"
        
        **Compliance & Risk:**
        - "What potential compliance risks appear in the complaint data?"
        - "How do complaint resolution timeframes vary across products?"
        """)
        
        # Event handlers
        def submit_question(question, history):
            return rag_interface.process_query(question, history)
        
        def clear_chat():
            return rag_interface.clear_conversation()
        
        def refresh_status():
            return rag_interface.get_system_status()
        
        def update_stats():
            return rag_interface.get_session_stats()
        
        # Connect event handlers
        submit_btn.click(
            fn=submit_question,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot, sources_display, metrics_display, status_display]
        )
        
        msg.submit(
            fn=submit_question,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot, sources_display, metrics_display, status_display]
        )
        
        clear_btn.click(
            fn=clear_chat,
            outputs=[chatbot, sources_display, metrics_display, status_display]
        )
        
        refresh_status_btn.click(
            fn=refresh_status,
            outputs=[status_display]
        )
        
        get_stats_btn.click(
            fn=update_stats,
            outputs=[stats_display]
        )
        
        # Initialize status on load
        demo.load(
            fn=refresh_status,
            outputs=[status_display]
        )
    
    return demo


def main():
    """Main application entry point."""
    print("🚀 Starting Professional CrediTrust RAG System")
    print("=" * 60)
    
    try:
        # Create interface
        demo = create_professional_interface()
        
        print("✅ Interface created successfully!")
        print("🌐 Launching web application...")
        
        # Launch with professional configuration
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            debug=False,
            show_error=True,
            show_tips=True,
            enable_queue=True,
            max_threads=10
        )
        
    except Exception as e:
        print(f"❌ Failed to start application: {e}")
        logger.exception("Application startup error")


if __name__ == "__main__":
    main()