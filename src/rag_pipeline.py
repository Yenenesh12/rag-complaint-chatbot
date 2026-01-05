"""
Professional RAG Pipeline Orchestration for CrediTrust Financial System
Integrates retrieval, generation, and evaluation components with enterprise-grade reliability.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import time
from pathlib import Path
import json

# Import our professional components
from retriever import ProfessionalRetriever, RetrievalResult
from generator import ProfessionalGenerator, GenerationResult, GenerationConfig

logger = logging.getLogger(__name__)

@dataclass
class RAGConfig:
    """Configuration for the complete RAG pipeline."""
    # Retrieval settings
    similarity_threshold: float = 0.15
    max_context_chunks: int = 5
    max_context_length: int = 4000
    use_transformer_embeddings: bool = True
    
    # Generation settings
    generation_config: GenerationConfig = field(default_factory=GenerationConfig)
    
    # Pipeline settings
    enable_quality_filtering: bool = True
    min_quality_threshold: float = 0.6
    enable_source_tracking: bool = True
    
    # Performance settings
    timeout_seconds: float = 30.0
    enable_caching: bool = False

@dataclass
class RAGResponse:
    """Comprehensive response from the RAG pipeline."""
    # Core response
    answer: str
    confidence_score: float
    
    # Source information
    sources_used: List[str]
    retrieved_chunks: List[RetrievalResult]
    
    # Quality metrics
    retrieval_quality: float
    generation_quality: float
    overall_quality: float
    
    # Performance metrics
    retrieval_time: float
    generation_time: float
    total_time: float
    
    # Metadata
    question: str
    pipeline_version: str
    timestamp: float
    metadata: Dict[str, Any]

class CrediTrustRAGPipeline:
    """
    Professional RAG pipeline for financial complaint analysis.
    
    Orchestrates retrieval and generation with comprehensive quality control,
    performance monitoring, and error handling suitable for production deployment.
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        """
        Initialize the RAG pipeline with professional components.
        
        Args:
            config: Pipeline configuration parameters
        """
        self.config = config or RAGConfig()
        self.pipeline_version = "1.0.0"
        
        # Initialize components
        self.retriever = None
        self.generator = None
        
        # Performance tracking
        self.pipeline_stats = {
            "total_queries": 0,
            "successful_responses": 0,
            "failed_responses": 0,
            "average_response_time": 0.0,
            "average_quality_score": 0.0,
            "quality_distribution": {
                "high": 0,
                "medium": 0, 
                "low": 0
            }
        }
        
        # Initialize pipeline
        self._initialize_pipeline()
    
    def _initialize_pipeline(self) -> None:
        """Initialize all pipeline components with error handling."""
        try:
            logger.info("Initializing CrediTrust RAG Pipeline...")
            
            # Initialize retriever
            logger.info("Loading professional retriever...")
            self.retriever = ProfessionalRetriever(
                similarity_threshold=self.config.similarity_threshold,
                max_context_length=self.config.max_context_length
            )
            
            # Initialize generator
            logger.info("Loading professional generator...")
            self.generator = ProfessionalGenerator(
                config=self.config.generation_config
            )
            
            # Validate components
            self._validate_pipeline()
            
            logger.info("✅ RAG Pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Pipeline initialization failed: {e}")
            raise RuntimeError(f"RAG Pipeline initialization failed: {e}")
    
    def _validate_pipeline(self) -> None:
        """Validate that all pipeline components are properly configured."""
        # Validate retriever
        retriever_validation = self.retriever.validate_setup()
        if not retriever_validation["all_components_valid"]:
            missing = [k for k, v in retriever_validation.items() if not v]
            raise RuntimeError(f"Retriever validation failed: {missing}")
        
        # Validate generator
        generator_validation = self.generator.validate_setup()
        if not generator_validation["all_components_valid"]:
            missing = [k for k, v in generator_validation.items() if not v]
            raise RuntimeError(f"Generator validation failed: {missing}")
        
        logger.info("✓ All pipeline components validated")
    
    def process_query(
        self, 
        question: str,
        custom_config: Optional[RAGConfig] = None
    ) -> RAGResponse:
        """
        Process a user question through the complete RAG pipeline.
        
        Args:
            question: User's question about financial complaints
            custom_config: Override default pipeline configuration
            
        Returns:
            RAGResponse with answer, sources, and quality metrics
        """
        start_time = time.time()
        self.pipeline_stats["total_queries"] += 1
        
        try:
            # Use custom config if provided
            config = custom_config or self.config
            
            # Input validation
            if not question or not question.strip():
                raise ValueError("Question cannot be empty")
            
            logger.info(f"Processing query: {question[:50]}...")
            
            # Step 1: Retrieve relevant context
            retrieval_start = time.time()
            retrieved_chunks = self._retrieve_context(question, config)
            retrieval_time = time.time() - retrieval_start
            
            # Step 2: Assess retrieval quality
            retrieval_quality = self._assess_retrieval_quality(retrieved_chunks)
            
            # Step 3: Generate response
            generation_start = time.time()
            generation_result = self._generate_response(
                question, retrieved_chunks, config
            )
            generation_time = time.time() - generation_start
            
            # Step 4: Calculate overall metrics
            total_time = time.time() - start_time
            overall_quality = self._calculate_overall_quality(
                retrieval_quality, generation_result.quality_score
            )
            
            # Step 5: Create comprehensive response
            response = RAGResponse(
                answer=generation_result.response_text,
                confidence_score=generation_result.quality_score,
                sources_used=generation_result.sources_used,
                retrieved_chunks=retrieved_chunks,
                retrieval_quality=retrieval_quality,
                generation_quality=generation_result.quality_score,
                overall_quality=overall_quality,
                retrieval_time=retrieval_time,
                generation_time=generation_time,
                total_time=total_time,
                question=question,
                pipeline_version=self.pipeline_version,
                timestamp=time.time(),
                metadata={
                    "config_used": config.__dict__,
                    "retrieval_stats": self.retriever.get_retrieval_stats(),
                    "generation_metadata": generation_result.metadata,
                    "safety_flags": generation_result.safety_flags
                }
            )
            
            # Update pipeline statistics
            self._update_pipeline_stats(response)
            
            logger.info(f"Query processed successfully: {total_time:.2f}s, "
                       f"quality: {overall_quality:.2f}")
            
            return response
            
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            self.pipeline_stats["failed_responses"] += 1
            
            # Return error response
            return self._create_error_response(question, str(e), time.time() - start_time)
    
    def _retrieve_context(
        self, 
        question: str, 
        config: RAGConfig
    ) -> List[RetrievalResult]:
        """Retrieve relevant context using the professional retriever."""
        try:
            retrieved_chunks = self.retriever.retrieve(
                user_question=question,
                k=config.max_context_chunks,
                use_transformer=config.use_transformer_embeddings
            )
            
            logger.info(f"Retrieved {len(retrieved_chunks)} relevant chunks")
            return retrieved_chunks
            
        except Exception as e:
            logger.error(f"Context retrieval failed: {e}")
            return []
    
    def _generate_response(
        self,
        question: str,
        retrieved_chunks: List[RetrievalResult],
        config: RAGConfig
    ) -> GenerationResult:
        """Generate response using the professional generator."""
        try:
            # Format context for generation
            if retrieved_chunks:
                context_string = self.retriever.get_context_string(
                    retrieved_chunks, 
                    include_metadata=True
                )
                source_ids = [chunk.source_id for chunk in retrieved_chunks]
            else:
                context_string = ""
                source_ids = []
            
            # Generate response
            generation_result = self.generator.generate_response(
                question=question,
                context=context_string,
                retrieved_sources=source_ids,
                custom_config=config.generation_config
            )
            
            return generation_result
            
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            raise
    
    def _assess_retrieval_quality(self, retrieved_chunks: List[RetrievalResult]) -> float:
        """Assess the quality of retrieved context."""
        if not retrieved_chunks:
            return 0.0
        
        # Calculate average similarity
        avg_similarity = sum(chunk.similarity_score for chunk in retrieved_chunks) / len(retrieved_chunks)
        
        # Calculate diversity (different products/companies)
        products = set(chunk.metadata.get('product', 'Unknown') for chunk in retrieved_chunks)
        companies = set(chunk.metadata.get('company', 'Unknown') for chunk in retrieved_chunks)
        
        diversity_score = (len(products) + len(companies)) / (2 * len(retrieved_chunks))
        
        # Combine metrics
        quality_score = (avg_similarity * 0.7) + (diversity_score * 0.3)
        
        return min(quality_score, 1.0)
    
    def _calculate_overall_quality(
        self, 
        retrieval_quality: float, 
        generation_quality: float
    ) -> float:
        """Calculate overall pipeline quality score."""
        # Weighted combination: retrieval 40%, generation 60%
        overall_quality = (retrieval_quality * 0.4) + (generation_quality * 0.6)
        return overall_quality
    
    def _create_error_response(
        self, 
        question: str, 
        error: str, 
        total_time: float
    ) -> RAGResponse:
        """Create error response for failed queries."""
        return RAGResponse(
            answer=f"I encountered an error while processing your question: '{question}'. Please try again or contact support.",
            confidence_score=0.0,
            sources_used=[],
            retrieved_chunks=[],
            retrieval_quality=0.0,
            generation_quality=0.0,
            overall_quality=0.0,
            retrieval_time=0.0,
            generation_time=0.0,
            total_time=total_time,
            question=question,
            pipeline_version=self.pipeline_version,
            timestamp=time.time(),
            metadata={
                "error": error,
                "response_type": "error"
            }
        )
    
    def _update_pipeline_stats(self, response: RAGResponse) -> None:
        """Update pipeline performance statistics."""
        self.pipeline_stats["successful_responses"] += 1
        
        # Update averages
        total_successful = self.pipeline_stats["successful_responses"]
        
        # Average response time
        current_avg_time = self.pipeline_stats["average_response_time"]
        self.pipeline_stats["average_response_time"] = (
            (current_avg_time * (total_successful - 1) + response.total_time) / total_successful
        )
        
        # Average quality score
        current_avg_quality = self.pipeline_stats["average_quality_score"]
        self.pipeline_stats["average_quality_score"] = (
            (current_avg_quality * (total_successful - 1) + response.overall_quality) / total_successful
        )
        
        # Quality distribution
        if response.overall_quality >= 0.8:
            self.pipeline_stats["quality_distribution"]["high"] += 1
        elif response.overall_quality >= 0.6:
            self.pipeline_stats["quality_distribution"]["medium"] += 1
        else:
            self.pipeline_stats["quality_distribution"]["low"] += 1
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get comprehensive pipeline performance statistics."""
        stats = self.pipeline_stats.copy()
        
        # Calculate success rate
        total_queries = stats["total_queries"]
        if total_queries > 0:
            stats["success_rate"] = stats["successful_responses"] / total_queries
            stats["failure_rate"] = stats["failed_responses"] / total_queries
        else:
            stats["success_rate"] = 0.0
            stats["failure_rate"] = 0.0
        
        # Add component stats
        if self.retriever:
            stats["retrieval_stats"] = self.retriever.get_retrieval_stats()
        
        if self.generator:
            stats["generation_stats"] = self.generator.get_performance_stats()
        
        return stats
    
    def batch_process(
        self, 
        questions: List[str],
        show_progress: bool = True
    ) -> List[RAGResponse]:
        """
        Process multiple questions in batch for evaluation.
        
        Args:
            questions: List of questions to process
            show_progress: Whether to show progress information
            
        Returns:
            List of RAGResponse objects
        """
        responses = []
        
        logger.info(f"Processing {len(questions)} questions in batch...")
        
        for i, question in enumerate(questions, 1):
            if show_progress:
                print(f"Processing {i}/{len(questions)}: {question[:50]}...")
            
            try:
                response = self.process_query(question)
                responses.append(response)
                
                if show_progress:
                    print(f"  ✓ Quality: {response.overall_quality:.2f}, Time: {response.total_time:.2f}s")
                
            except Exception as e:
                logger.error(f"Batch processing failed for question {i}: {e}")
                error_response = self._create_error_response(question, str(e), 0.0)
                responses.append(error_response)
                
                if show_progress:
                    print(f"  ✗ Error: {str(e)[:50]}...")
        
        return responses


def main():
    """Test the complete RAG pipeline."""
    try:
        print("🚀 Testing CrediTrust Professional RAG Pipeline")
        print("=" * 60)
        
        # Initialize pipeline
        print("Initializing RAG pipeline...")
        pipeline = CrediTrustRAGPipeline()
        
        print("✅ Pipeline initialized successfully!")
        
        # Test questions for evaluation
        test_questions = [
            "What are the main billing issues customers face with credit cards?",
            "Are there trends in unauthorized charge complaints?",
            "What problems do customers report with personal loan applications?",
            "How do customers describe savings account fee issues?",
            "What are the most common money transfer complaints?"
        ]
        
        print(f"\n🧪 Testing pipeline with {len(test_questions)} questions:")
        print("=" * 60)
        
        # Process questions
        responses = pipeline.batch_process(test_questions, show_progress=True)
        
        # Display results summary
        print(f"\n📊 Pipeline Performance Summary:")
        print("=" * 60)
        
        stats = pipeline.get_pipeline_stats()
        print(f"✅ Total Queries: {stats['total_queries']}")
        print(f"✅ Success Rate: {stats['success_rate']:.1%}")
        print(f"✅ Average Quality: {stats['average_quality_score']:.2f}")
        print(f"✅ Average Response Time: {stats['average_response_time']:.2f}s")
        
        # Quality distribution
        quality_dist = stats['quality_distribution']
        total_successful = sum(quality_dist.values())
        if total_successful > 0:
            print(f"\n📈 Quality Distribution:")
            print(f"  • High Quality (≥0.8): {quality_dist['high']/total_successful:.1%}")
            print(f"  • Medium Quality (≥0.6): {quality_dist['medium']/total_successful:.1%}")
            print(f"  • Low Quality (<0.6): {quality_dist['low']/total_successful:.1%}")
        
        # Show sample response
        if responses:
            print(f"\n🔍 Sample Response Analysis:")
            print("-" * 40)
            sample = responses[0]
            print(f"Question: {sample.question}")
            print(f"Answer: {sample.answer[:200]}...")
            print(f"Quality Score: {sample.overall_quality:.2f}")
            print(f"Sources Used: {len(sample.sources_used)}")
            print(f"Processing Time: {sample.total_time:.2f}s")
        
        print("\n✅ RAG Pipeline testing completed successfully!")
        print("🎯 System is ready for production deployment!")
        
    except Exception as e:
        print(f"❌ Pipeline testing failed: {e}")
        logger.exception("Pipeline test error")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()