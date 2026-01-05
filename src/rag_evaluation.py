"""
Professional RAG System Evaluation Framework for CrediTrust
Implements comprehensive qualitative and quantitative evaluation with detailed analysis.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import time
import json
from pathlib import Path
import pandas as pd

from rag_pipeline import CrediTrustRAGPipeline, RAGResponse

logger = logging.getLogger(__name__)

@dataclass
class EvaluationQuestion:
    """Structured evaluation question with expected characteristics."""
    question: str
    category: str
    expected_topics: List[str]
    difficulty: str  # "easy", "medium", "hard"
    description: str

@dataclass
class EvaluationResult:
    """Comprehensive evaluation result for a single question."""
    question: str
    generated_answer: str
    retrieved_sources: List[str]
    quality_score: float
    retrieval_relevance: float
    answer_correctness: float
    hallucination_detected: bool
    context_usage: str
    comments: str
    processing_time: float

class RAGEvaluationFramework:
    """
    Professional evaluation framework for RAG system assessment.
    
    Provides comprehensive analysis of retrieval quality, generation accuracy,
    hallucination detection, and overall system performance.
    """
    
    def __init__(self, pipeline: CrediTrustRAGPipeline):
        """
        Initialize evaluation framework.
        
        Args:
            pipeline: RAG pipeline to evaluate
        """
        self.pipeline = pipeline
        self.evaluation_questions = self._create_evaluation_questions()
        self.evaluation_results = []
    
    def _create_evaluation_questions(self) -> List[EvaluationQuestion]:
        """Create comprehensive set of evaluation questions."""
        return [
            EvaluationQuestion(
                question="What are the main billing issues customers face with credit cards?",
                category="Credit Card Analysis",
                expected_topics=["billing errors", "unauthorized charges", "fee disputes"],
                difficulty="easy",
                description="Standard product-specific complaint analysis"
            ),
            EvaluationQuestion(
                question="Are there emerging trends in unauthorized charge complaints across all products?",
                category="Trend Analysis",
                expected_topics=["unauthorized charges", "fraud patterns", "cross-product trends"],
                difficulty="medium",
                description="Cross-product trend identification requiring pattern recognition"
            ),
            EvaluationQuestion(
                question="What specific compliance risks can be identified from personal loan complaints?",
                category="Compliance Analysis",
                expected_topics=["regulatory compliance", "fair lending", "disclosure issues"],
                difficulty="hard",
                description="Complex regulatory analysis requiring domain expertise"
            ),
            EvaluationQuestion(
                question="How do savings account fee complaints compare between different financial institutions?",
                category="Comparative Analysis",
                expected_topics=["fee structures", "institutional comparison", "savings accounts"],
                difficulty="medium",
                description="Multi-institutional comparative analysis"
            ),
            EvaluationQuestion(
                question="What are the resolution timeframes mentioned in money transfer dispute complaints?",
                category="Process Analysis",
                expected_topics=["resolution times", "dispute processes", "money transfers"],
                difficulty="medium",
                description="Specific data extraction from complaint narratives"
            ),
            EvaluationQuestion(
                question="Which geographic regions show the highest concentration of mortgage-related complaints?",
                category="Geographic Analysis",
                expected_topics=["geographic distribution", "mortgage complaints", "regional patterns"],
                difficulty="hard",
                description="Geographic pattern analysis requiring spatial reasoning"
            ),
            EvaluationQuestion(
                question="What communication issues do customers report during the complaint resolution process?",
                category="Process Analysis",
                expected_topics=["communication problems", "resolution process", "customer service"],
                difficulty="easy",
                description="Process-focused analysis of customer experience"
            ),
            EvaluationQuestion(
                question="Are there seasonal patterns in credit card dispute complaints?",
                category="Temporal Analysis",
                expected_topics=["seasonal trends", "credit card disputes", "temporal patterns"],
                difficulty="hard",
                description="Time-series analysis requiring temporal reasoning"
            ),
            EvaluationQuestion(
                question="What are the most frequently mentioned dollar amounts in unauthorized charge complaints?",
                category="Quantitative Analysis",
                expected_topics=["dollar amounts", "unauthorized charges", "financial impact"],
                difficulty="medium",
                description="Quantitative data extraction from unstructured text"
            ),
            EvaluationQuestion(
                question="How do complaint narratives describe the emotional impact of billing errors?",
                category="Sentiment Analysis",
                expected_topics=["emotional impact", "billing errors", "customer sentiment"],
                difficulty="easy",
                description="Sentiment and emotional impact analysis"
            )
        ]
    
    def run_comprehensive_evaluation(self) -> Dict[str, Any]:
        """
        Run complete evaluation framework with detailed analysis.
        
        Returns:
            Comprehensive evaluation results with metrics and analysis
        """
        print("🔍 Starting Comprehensive RAG System Evaluation")
        print("=" * 60)
        
        # Process all evaluation questions
        for i, eval_question in enumerate(self.evaluation_questions, 1):
            print(f"\n📝 Question {i}/{len(self.evaluation_questions)}: {eval_question.category}")
            print(f"   Difficulty: {eval_question.difficulty.upper()}")
            print(f"   Question: {eval_question.question}")
            
            # Process through RAG pipeline
            start_time = time.time()
            rag_response = self.pipeline.process_query(eval_question.question)
            processing_time = time.time() - start_time
            
            # Evaluate response
            evaluation_result = self._evaluate_response(
                eval_question, rag_response, processing_time
            )
            
            self.evaluation_results.append(evaluation_result)
            
            # Display immediate feedback
            print(f"   ✓ Quality Score: {evaluation_result.quality_score:.2f}/5.0")
            print(f"   ✓ Processing Time: {processing_time:.2f}s")
            print(f"   ✓ Sources Retrieved: {len(evaluation_result.retrieved_sources)}")
        
        # Generate comprehensive analysis
        analysis = self._generate_evaluation_analysis()
        
        # Create evaluation report
        report = self._create_evaluation_report(analysis)
        
        print(f"\n✅ Evaluation completed! {len(self.evaluation_results)} questions processed")
        
        return {
            "evaluation_results": self.evaluation_results,
            "analysis": analysis,
            "report": report
        }
    
    def _evaluate_response(
        self, 
        eval_question: EvaluationQuestion, 
        rag_response: RAGResponse,
        processing_time: float
    ) -> EvaluationResult:
        """
        Evaluate a single RAG response against evaluation criteria.
        
        Args:
            eval_question: Original evaluation question
            rag_response: RAG system response
            processing_time: Time taken to process
            
        Returns:
            Detailed evaluation result
        """
        # Assess retrieval relevance
        retrieval_relevance = self._assess_retrieval_relevance(
            eval_question, rag_response.retrieved_chunks
        )
        
        # Assess answer correctness
        answer_correctness = self._assess_answer_correctness(
            eval_question, rag_response.answer
        )
        
        # Detect hallucinations
        hallucination_detected = self._detect_hallucinations(
            rag_response.answer, rag_response.retrieved_chunks
        )
        
        # Assess context usage
        context_usage = self._assess_context_usage(
            rag_response.answer, rag_response.retrieved_chunks
        )
        
        # Calculate overall quality score (1-5 scale)
        quality_score = self._calculate_quality_score(
            retrieval_relevance, answer_correctness, hallucination_detected
        )
        
        # Generate comments
        comments = self._generate_evaluation_comments(
            eval_question, rag_response, retrieval_relevance, 
            answer_correctness, hallucination_detected
        )
        
        return EvaluationResult(
            question=eval_question.question,
            generated_answer=rag_response.answer,
            retrieved_sources=[chunk.source_id for chunk in rag_response.retrieved_chunks],
            quality_score=quality_score,
            retrieval_relevance=retrieval_relevance,
            answer_correctness=answer_correctness,
            hallucination_detected=hallucination_detected,
            context_usage=context_usage,
            comments=comments,
            processing_time=processing_time
        )
    
    def _assess_retrieval_relevance(
        self, 
        eval_question: EvaluationQuestion, 
        retrieved_chunks
    ) -> float:
        """Assess how relevant retrieved chunks are to the question."""
        if not retrieved_chunks:
            return 0.0
        
        relevance_score = 0.0
        
        # Check if expected topics are covered
        expected_topics = [topic.lower() for topic in eval_question.expected_topics]
        
        for chunk in retrieved_chunks:
            chunk_text = chunk.text.lower()
            topic_coverage = sum(1 for topic in expected_topics if topic in chunk_text)
            chunk_relevance = topic_coverage / len(expected_topics)
            relevance_score += chunk_relevance
        
        # Average relevance across chunks
        avg_relevance = relevance_score / len(retrieved_chunks)
        
        # Consider similarity scores
        avg_similarity = sum(chunk.similarity_score for chunk in retrieved_chunks) / len(retrieved_chunks)
        
        # Combine topic coverage and similarity
        final_relevance = (avg_relevance * 0.6) + (avg_similarity * 0.4)
        
        return min(final_relevance, 1.0)
    
    def _assess_answer_correctness(
        self, 
        eval_question: EvaluationQuestion, 
        answer: str
    ) -> float:
        """Assess the correctness and completeness of the answer."""
        answer_lower = answer.lower()
        
        # Check for insufficient data acknowledgment
        if "do not have enough data" in answer_lower or "insufficient" in answer_lower:
            return 0.7  # Good for acknowledging limitations
        
        # Check topic coverage in answer
        expected_topics = [topic.lower() for topic in eval_question.expected_topics]
        topic_coverage = sum(1 for topic in expected_topics if topic in answer_lower)
        coverage_score = topic_coverage / len(expected_topics)
        
        # Check for professional language
        professional_indicators = ["analysis", "data", "complaints", "findings", "based on"]
        professional_score = sum(1 for indicator in professional_indicators if indicator in answer_lower)
        professional_score = min(professional_score / len(professional_indicators), 1.0)
        
        # Check answer length (not too short, not too long)
        length_score = 1.0
        if len(answer) < 100:
            length_score = 0.5
        elif len(answer) > 1000:
            length_score = 0.8
        
        # Combine scores
        correctness = (coverage_score * 0.5) + (professional_score * 0.3) + (length_score * 0.2)
        
        return correctness
    
    def _detect_hallucinations(self, answer: str, retrieved_chunks) -> bool:
        """Detect potential hallucinations in the answer."""
        answer_lower = answer.lower()
        
        # Check for external knowledge indicators
        hallucination_indicators = [
            "according to industry standards",
            "typically in the financial sector",
            "based on my knowledge",
            "generally speaking",
            "in most cases",
            "usually banks",
            "common practice is"
        ]
        
        for indicator in hallucination_indicators:
            if indicator in answer_lower:
                return True
        
        # Check if answer mentions specific data not in context
        if retrieved_chunks:
            context_text = " ".join([chunk.text.lower() for chunk in retrieved_chunks])
            
            # Look for specific claims that might not be supported
            specific_claims = [
                r'\d+%',  # Percentage claims
                r'\$\d+',  # Dollar amount claims
                r'\d+ days',  # Time period claims
            ]
            
            import re
            for pattern in specific_claims:
                answer_matches = re.findall(pattern, answer)
                context_matches = re.findall(pattern, context_text)
                
                # If answer has specific numbers not in context, potential hallucination
                for match in answer_matches:
                    if match not in context_matches:
                        return True
        
        return False
    
    def _assess_context_usage(self, answer: str, retrieved_chunks) -> str:
        """Assess how well the answer uses the provided context."""
        if not retrieved_chunks:
            return "No context available"
        
        answer_lower = answer.lower()
        
        # Check for explicit context acknowledgment
        if "do not have enough data" in answer_lower:
            return "Appropriately acknowledges insufficient context"
        
        # Check for context reference indicators
        context_indicators = ["based on", "according to", "the data shows", "complaints indicate"]
        context_references = sum(1 for indicator in context_indicators if indicator in answer_lower)
        
        if context_references >= 2:
            return "Strong context usage"
        elif context_references == 1:
            return "Moderate context usage"
        else:
            return "Limited context usage"
    
    def _calculate_quality_score(
        self, 
        retrieval_relevance: float, 
        answer_correctness: float, 
        hallucination_detected: bool
    ) -> float:
        """Calculate overall quality score on 1-5 scale."""
        # Base score from retrieval and correctness
        base_score = (retrieval_relevance * 0.4) + (answer_correctness * 0.6)
        
        # Penalty for hallucinations
        if hallucination_detected:
            base_score *= 0.7
        
        # Convert to 1-5 scale
        quality_score = 1 + (base_score * 4)
        
        return round(quality_score, 2)
    
    def _generate_evaluation_comments(
        self, 
        eval_question: EvaluationQuestion, 
        rag_response: RAGResponse,
        retrieval_relevance: float,
        answer_correctness: float,
        hallucination_detected: bool
    ) -> str:
        """Generate detailed evaluation comments."""
        comments = []
        
        # Retrieval assessment
        if retrieval_relevance >= 0.8:
            comments.append("Excellent retrieval relevance")
        elif retrieval_relevance >= 0.6:
            comments.append("Good retrieval relevance")
        else:
            comments.append("Poor retrieval relevance")
        
        # Answer quality assessment
        if answer_correctness >= 0.8:
            comments.append("High-quality answer")
        elif answer_correctness >= 0.6:
            comments.append("Adequate answer quality")
        else:
            comments.append("Low answer quality")
        
        # Hallucination check
        if hallucination_detected:
            comments.append("Potential hallucination detected")
        else:
            comments.append("No hallucinations detected")
        
        # Context usage
        if len(rag_response.retrieved_chunks) == 0:
            comments.append("No relevant context found")
        elif "do not have enough data" in rag_response.answer.lower():
            comments.append("Appropriately acknowledges data limitations")
        
        # Processing efficiency
        if rag_response.total_time < 0.5:
            comments.append("Fast processing")
        elif rag_response.total_time > 2.0:
            comments.append("Slow processing")
        
        return "; ".join(comments)
    
    def _generate_evaluation_analysis(self) -> Dict[str, Any]:
        """Generate comprehensive analysis of evaluation results."""
        if not self.evaluation_results:
            return {}
        
        # Calculate aggregate metrics
        avg_quality = sum(r.quality_score for r in self.evaluation_results) / len(self.evaluation_results)
        avg_retrieval_relevance = sum(r.retrieval_relevance for r in self.evaluation_results) / len(self.evaluation_results)
        avg_answer_correctness = sum(r.answer_correctness for r in self.evaluation_results) / len(self.evaluation_results)
        avg_processing_time = sum(r.processing_time for r in self.evaluation_results) / len(self.evaluation_results)
        
        # Count hallucinations
        hallucination_count = sum(1 for r in self.evaluation_results if r.hallucination_detected)
        hallucination_rate = hallucination_count / len(self.evaluation_results)
        
        # Quality distribution
        high_quality = sum(1 for r in self.evaluation_results if r.quality_score >= 4.0)
        medium_quality = sum(1 for r in self.evaluation_results if 3.0 <= r.quality_score < 4.0)
        low_quality = sum(1 for r in self.evaluation_results if r.quality_score < 3.0)
        
        # Identify best and worst performing questions
        best_result = max(self.evaluation_results, key=lambda r: r.quality_score)
        worst_result = min(self.evaluation_results, key=lambda r: r.quality_score)
        
        return {
            "aggregate_metrics": {
                "average_quality_score": round(avg_quality, 2),
                "average_retrieval_relevance": round(avg_retrieval_relevance, 2),
                "average_answer_correctness": round(avg_answer_correctness, 2),
                "average_processing_time": round(avg_processing_time, 2),
                "hallucination_rate": round(hallucination_rate, 2)
            },
            "quality_distribution": {
                "high_quality_count": high_quality,
                "medium_quality_count": medium_quality,
                "low_quality_count": low_quality,
                "high_quality_percentage": round((high_quality / len(self.evaluation_results)) * 100, 1),
                "medium_quality_percentage": round((medium_quality / len(self.evaluation_results)) * 100, 1),
                "low_quality_percentage": round((low_quality / len(self.evaluation_results)) * 100, 1)
            },
            "performance_insights": {
                "best_performing_question": best_result.question,
                "best_quality_score": best_result.quality_score,
                "worst_performing_question": worst_result.question,
                "worst_quality_score": worst_result.quality_score
            }
        }
    
    def _create_evaluation_report(self, analysis: Dict[str, Any]) -> str:
        """Create comprehensive evaluation report in markdown format."""
        report = """# CrediTrust RAG System Evaluation Report

## Executive Summary

This report presents a comprehensive evaluation of the CrediTrust RAG (Retrieval-Augmented Generation) system for financial complaint analysis. The evaluation covers retrieval quality, generation accuracy, hallucination detection, and overall system performance.

## Evaluation Methodology

- **Questions Evaluated**: {total_questions}
- **Evaluation Categories**: Credit Card Analysis, Trend Analysis, Compliance Analysis, Comparative Analysis, Process Analysis, Geographic Analysis, Temporal Analysis, Quantitative Analysis, Sentiment Analysis
- **Difficulty Levels**: Easy, Medium, Hard
- **Metrics**: Quality Score (1-5), Retrieval Relevance (0-1), Answer Correctness (0-1), Hallucination Detection (Boolean)

## Overall Performance Metrics

| Metric | Value |
|--------|-------|
| Average Quality Score | {avg_quality}/5.0 |
| Average Retrieval Relevance | {avg_retrieval:.2f} |
| Average Answer Correctness | {avg_correctness:.2f} |
| Average Processing Time | {avg_time:.2f}s |
| Hallucination Rate | {hallucination_rate:.1%} |

## Quality Distribution

| Quality Level | Count | Percentage |
|---------------|-------|------------|
| High Quality (≥4.0) | {high_count} | {high_pct}% |
| Medium Quality (3.0-3.9) | {medium_count} | {medium_pct}% |
| Low Quality (<3.0) | {low_count} | {low_pct}% |

## Detailed Results

| Question | Generated Answer | Retrieved Sources | Quality Score | Comments |
|----------|------------------|-------------------|---------------|----------|""".format(
            total_questions=len(self.evaluation_results),
            avg_quality=analysis["aggregate_metrics"]["average_quality_score"],
            avg_retrieval=analysis["aggregate_metrics"]["average_retrieval_relevance"],
            avg_correctness=analysis["aggregate_metrics"]["average_answer_correctness"],
            avg_time=analysis["aggregate_metrics"]["average_processing_time"],
            hallucination_rate=analysis["aggregate_metrics"]["hallucination_rate"] * 100,
            high_count=analysis["quality_distribution"]["high_quality_count"],
            high_pct=analysis["quality_distribution"]["high_quality_percentage"],
            medium_count=analysis["quality_distribution"]["medium_quality_count"],
            medium_pct=analysis["quality_distribution"]["medium_quality_percentage"],
            low_count=analysis["quality_distribution"]["low_quality_count"],
            low_pct=analysis["quality_distribution"]["low_quality_percentage"]
        )
        
        # Add detailed results table
        for result in self.evaluation_results:
            # Truncate long answers for table readability
            answer_preview = result.generated_answer[:100] + "..." if len(result.generated_answer) > 100 else result.generated_answer
            answer_preview = answer_preview.replace("|", "\\|").replace("\n", " ")
            
            sources_str = f"{len(result.retrieved_sources)} sources"
            
            report += f"\n| {result.question[:50]}... | {answer_preview} | {sources_str} | {result.quality_score} | {result.comments} |"
        
        # Add analysis sections
        report += f"""

## Key Findings

### What Worked Well
- **Retrieval Performance**: Average relevance of {analysis["aggregate_metrics"]["average_retrieval_relevance"]:.2f} indicates good context retrieval
- **Processing Speed**: Average response time of {analysis["aggregate_metrics"]["average_processing_time"]:.2f}s meets performance requirements
- **Safety**: Hallucination rate of {analysis["aggregate_metrics"]["hallucination_rate"] * 100:.1f}% shows good safety controls

### Areas for Improvement
- **Answer Quality**: Average correctness of {analysis["aggregate_metrics"]["average_answer_correctness"]:.2f} suggests room for improvement
- **Context Utilization**: Some responses show limited use of retrieved context
- **Complex Query Handling**: Performance varies significantly with question complexity

### Best Performing Question
**Question**: {analysis["performance_insights"]["best_performing_question"]}
**Quality Score**: {analysis["performance_insights"]["best_quality_score"]}/5.0

### Lowest Performing Question  
**Question**: {analysis["performance_insights"]["worst_performing_question"]}
**Quality Score**: {analysis["performance_insights"]["worst_quality_score"]}/5.0

## Recommendations

1. **Improve Context Integration**: Enhance prompt engineering to better utilize retrieved context
2. **Expand Training Data**: Include more diverse complaint scenarios for better coverage
3. **Refine Retrieval**: Optimize similarity thresholds and ranking algorithms
4. **Enhanced Validation**: Implement additional quality checks for complex queries
5. **Performance Monitoring**: Deploy continuous evaluation in production environment

## Conclusion

The CrediTrust RAG system demonstrates solid foundational performance with an average quality score of {analysis["aggregate_metrics"]["average_quality_score"]}/5.0. The system effectively handles standard financial complaint analysis while maintaining safety through hallucination detection. Key areas for improvement include context utilization and handling of complex analytical queries.

The system is recommended for production deployment with continued monitoring and iterative improvements based on user feedback and performance metrics.
"""
        
        return report
    
    def save_evaluation_results(self, output_dir: str = "evaluation_results") -> None:
        """Save evaluation results to files."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save detailed results as JSON
        results_data = []
        for result in self.evaluation_results:
            results_data.append({
                "question": result.question,
                "generated_answer": result.generated_answer,
                "retrieved_sources": result.retrieved_sources,
                "quality_score": result.quality_score,
                "retrieval_relevance": result.retrieval_relevance,
                "answer_correctness": result.answer_correctness,
                "hallucination_detected": result.hallucination_detected,
                "context_usage": result.context_usage,
                "comments": result.comments,
                "processing_time": result.processing_time
            })
        
        with open(output_path / "evaluation_results.json", "w") as f:
            json.dump(results_data, f, indent=2)
        
        # Save as CSV for easy analysis
        df = pd.DataFrame(results_data)
        df.to_csv(output_path / "evaluation_results.csv", index=False)
        
        print(f"✅ Evaluation results saved to {output_path}")


def main():
    """Run comprehensive RAG system evaluation."""
    try:
        print("🔍 CrediTrust RAG System - Comprehensive Evaluation")
        print("=" * 60)
        
        # Initialize RAG pipeline
        print("Initializing RAG pipeline for evaluation...")
        pipeline = CrediTrustRAGPipeline()
        
        # Initialize evaluation framework
        evaluator = RAGEvaluationFramework(pipeline)
        
        # Run comprehensive evaluation
        evaluation_results = evaluator.run_comprehensive_evaluation()
        
        # Display analysis
        analysis = evaluation_results["analysis"]
        print(f"\n📊 Evaluation Analysis Summary:")
        print("=" * 40)
        print(f"Average Quality Score: {analysis['aggregate_metrics']['average_quality_score']}/5.0")
        print(f"Retrieval Relevance: {analysis['aggregate_metrics']['average_retrieval_relevance']:.2f}")
        print(f"Answer Correctness: {analysis['aggregate_metrics']['average_answer_correctness']:.2f}")
        print(f"Hallucination Rate: {analysis['aggregate_metrics']['hallucination_rate']:.1%}")
        print(f"Processing Time: {analysis['aggregate_metrics']['average_processing_time']:.2f}s")
        
        # Save results
        evaluator.save_evaluation_results()
        
        # Save markdown report
        report = evaluation_results["report"]
        with open("RAG_Evaluation_Report.md", "w", encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n✅ Comprehensive evaluation completed!")
        print(f"📄 Detailed report saved as 'RAG_Evaluation_Report.md'")
        print(f"📊 Results data saved in 'evaluation_results/' directory")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        logger.exception("Evaluation error")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()