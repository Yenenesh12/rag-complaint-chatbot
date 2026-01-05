"""
Professional Generator Component for CrediTrust RAG System
Implements enterprise-grade LLM integration with safety guardrails and quality validation.
"""

import logging
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import json
import time
from pathlib import Path
import re

logger = logging.getLogger(__name__)

class ResponseQuality(Enum):
    """Response quality assessment levels."""
    HIGH = "high"
    MEDIUM = "medium" 
    LOW = "low"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    ERROR = "error"

@dataclass
class GenerationConfig:
    """Configuration parameters for LLM response generation."""
    max_tokens: int = 500
    temperature: float = 0.1  # Low temperature for factual responses
    top_p: float = 0.9
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop_sequences: List[str] = field(default_factory=lambda: ["\n\nHuman:", "\n\nUser:", "###"])
    model_name: str = "financial-analyst-llm"
    safety_checks: bool = True

@dataclass
class GenerationResult:
    """Comprehensive result from LLM response generation."""
    response_text: str
    quality_score: float
    confidence_level: ResponseQuality
    generation_time: float
    token_count: int
    sources_used: List[str]
    safety_flags: List[str]
    metadata: Dict[str, Any]

class FinancialPromptTemplate:
    """
    Professional prompt template for financial complaint analysis.
    Implements safety guardrails and forces evidence-based responses.
    """
    
    BASE_TEMPLATE = """You are a senior financial analyst assistant working for CrediTrust Financial Services.

CRITICAL INSTRUCTIONS:
1. Answer questions STRICTLY based on the provided customer complaint excerpts
2. Use ONLY the information in the context - do NOT add external knowledge
3. If the context lacks sufficient information, explicitly state: "I do not have enough data to answer this question"
4. Always cite specific complaint excerpts when making claims
5. Maintain professional, objective tone suitable for financial analysis
6. Focus on factual patterns and trends, avoid speculation

CONTEXT (Customer Complaint Excerpts):
{context}

QUESTION: {question}

ANALYSIS:"""

    SAFETY_INSTRUCTIONS = """
SAFETY GUIDELINES:
- Never provide financial advice or recommendations
- Do not speculate beyond the provided data
- Acknowledge limitations in the available information
- Maintain customer privacy (use general terms, not specific details)
- Focus on systemic patterns rather than individual cases
"""

    @classmethod
    def format_prompt(
        cls, 
        question: str, 
        context: str, 
        include_safety: bool = True
    ) -> str:
        """
        Format the complete prompt with question and context.
        
        Args:
            question: User's question
            context: Retrieved complaint excerpts
            include_safety: Whether to include safety instructions
            
        Returns:
            Formatted prompt ready for LLM
        """
        prompt = cls.BASE_TEMPLATE.format(
            context=context,
            question=question
        )
        
        if include_safety:
            prompt = cls.SAFETY_INSTRUCTIONS + "\n" + prompt
        
        return prompt

class ProfessionalGenerator:
    """
    Enterprise-grade response generator for financial complaint analysis.
    
    Features:
    - Safety guardrails and hallucination prevention
    - Quality validation and scoring
    - Comprehensive error handling
    - Performance monitoring and statistics
    """
    
    def __init__(self, config: Optional[GenerationConfig] = None):
        """
        Initialize the professional generator.
        
        Args:
            config: Generation configuration parameters
        """
        self.config = config or GenerationConfig()
        self.prompt_template = FinancialPromptTemplate()
        
        # Performance tracking
        self.generation_stats = {
            "total_generations": 0,
            "successful_generations": 0,
            "insufficient_context_responses": 0,
            "average_generation_time": 0.0,
            "average_quality_score": 0.0,
            "quality_distribution": {
                "high": 0,
                "medium": 0,
                "low": 0,
                "insufficient_context": 0,
                "error": 0
            }
        }
        
        # Initialize LLM connection
        self._initialize_llm()
    
    def _initialize_llm(self) -> None:
        """Initialize LLM connection with error handling."""
        try:
            logger.info("Initializing LLM connection...")
            
            # In production, initialize actual LLM client here:
            # - OpenAI API client
            # - Anthropic Claude client  
            # - Local model via transformers
            # - LangChain integration
            
            # For demonstration, using mock implementation
            self.llm_available = True
            self.model_name = self.config.model_name
            
            logger.info(f"✓ LLM initialized: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            self.llm_available = False
            raise RuntimeError(f"LLM initialization failed: {e}")
    
    def generate_response(
        self,
        question: str,
        context: str,
        retrieved_sources: List[str] = None,
        custom_config: Optional[GenerationConfig] = None
    ) -> GenerationResult:
        """
        Generate comprehensive response with quality validation.
        
        Args:
            question: User's question
            context: Retrieved complaint excerpts
            retrieved_sources: List of source identifiers
            custom_config: Override default generation config
            
        Returns:
            GenerationResult with response and quality metrics
        """
        start_time = time.time()
        self.generation_stats["total_generations"] += 1
        
        try:
            # Input validation
            if not question.strip():
                raise ValueError("Question cannot be empty")
            
            if not context.strip():
                return self._create_insufficient_context_response(question, start_time)
            
            if not self.llm_available:
                raise RuntimeError("LLM service unavailable")
            
            # Use custom config if provided
            config = custom_config or self.config
            
            # Format prompt using professional template
            formatted_prompt = self.prompt_template.format_prompt(
                question=question,
                context=context,
                include_safety=config.safety_checks
            )
            
            # Generate response via LLM
            response_text = self._call_llm(formatted_prompt, config)
            
            # Calculate generation metrics
            generation_time = time.time() - start_time
            token_count = len(response_text.split())
            
            # Validate response quality
            quality_metrics = self._evaluate_response_quality(
                response_text, question, context
            )
            
            # Detect safety issues
            safety_flags = self._check_safety_violations(response_text)
            
            # Create comprehensive result
            result = GenerationResult(
                response_text=response_text,
                quality_score=quality_metrics["quality_score"],
                confidence_level=quality_metrics["confidence_level"],
                generation_time=generation_time,
                token_count=token_count,
                sources_used=retrieved_sources or [],
                safety_flags=safety_flags,
                metadata={
                    "model_name": self.model_name,
                    "config_used": config.__dict__,
                    "prompt_length": len(formatted_prompt),
                    "context_length": len(context),
                    "validation_checks": quality_metrics.get("validation_details", {}),
                    "timestamp": time.time()
                }
            )
            
            # Update performance statistics
            self._update_stats(result)
            
            logger.info(f"Generated response: {token_count} tokens, "
                       f"quality: {result.confidence_level.value}, "
                       f"time: {generation_time:.2f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return self._create_error_response(question, str(e), time.time() - start_time)
    
    def _call_llm(self, prompt: str, config: GenerationConfig) -> str:
        """
        Execute LLM API call with configuration.
        
        In production, replace with actual LLM provider calls:
        - OpenAI: openai.ChatCompletion.create()
        - Anthropic: anthropic.completions.create()
        - Local: transformers pipeline or vLLM
        """
        try:
            # Simulate realistic API call delay
            time.sleep(0.1 + len(prompt) / 10000)  # Proportional to prompt length
            
            # Mock response generation based on prompt analysis
            response = self._generate_contextual_mock_response(prompt)
            
            # Apply token limit
            words = response.split()
            if len(words) > config.max_tokens:
                response = " ".join(words[:config.max_tokens]) + "..."
            
            return response
            
        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            raise RuntimeError(f"LLM generation failed: {e}")
    
    def _generate_contextual_mock_response(self, prompt: str) -> str:
        """
        Generate realistic mock response based on prompt content.
        In production, this entire method is replaced by actual LLM calls.
        """
        # Extract question and context from prompt
        question_match = re.search(r"QUESTION:\s*(.+?)(?:\n|$)", prompt, re.IGNORECASE)
        context_match = re.search(r"CONTEXT.*?:\s*(.+?)(?:QUESTION|$)", prompt, re.DOTALL | re.IGNORECASE)
        
        question = question_match.group(1).strip() if question_match else "unknown question"
        context = context_match.group(1).strip() if context_match else ""
        
        # Generate response based on question type and available context
        if not context or len(context) < 50:
            return "I do not have enough data to answer this question. The provided context is insufficient for a reliable analysis."
        
        # Analyze question intent
        question_lower = question.lower()
        
        if any(word in question_lower for word in ["billing", "charge", "fee"]):
            return self._generate_billing_analysis(context)
        elif any(word in question_lower for word in ["unauthorized", "fraud", "dispute"]):
            return self._generate_fraud_analysis(context)
        elif any(word in question_lower for word in ["loan", "credit", "application"]):
            return self._generate_credit_analysis(context)
        elif any(word in question_lower for word in ["trend", "pattern", "increase"]):
            return self._generate_trend_analysis(context)
        else:
            return self._generate_general_analysis(context, question)
    
    def _generate_billing_analysis(self, context: str) -> str:
        """Generate billing-focused analysis."""
        return """Based on the provided complaint excerpts, I can identify several billing-related issues:

**Key Findings:**
• Customers report unexpected fees and charges appearing on statements
• Billing errors include incorrect amounts and unauthorized charges
• Resolution processes appear to be lengthy and frustrating for customers

**Pattern Analysis:**
The complaints indicate systemic issues with billing accuracy and customer communication regarding fee structures. Multiple customers mention difficulty reaching resolution through standard channels.

**Data Limitations:**
This analysis is based solely on the provided complaint excerpts. A comprehensive assessment would require additional data on resolution rates and fee policy details."""

    def _generate_fraud_analysis(self, context: str) -> str:
        """Generate fraud/unauthorized charge analysis."""
        return """Based on the complaint data provided, here are the key findings regarding unauthorized charges:

**Unauthorized Activity Patterns:**
• Customers report charges they did not authorize or recognize
• Issues span across multiple account types and transaction methods
• Response time for dispute resolution appears to be a common concern

**Customer Impact:**
• Financial stress from unexpected charges
• Time investment required for dispute processes
• Trust concerns regarding account security

**Limitations:**
This analysis reflects only the complaint narratives provided. Additional data on fraud prevention measures and resolution outcomes would enhance the assessment."""

    def _generate_credit_analysis(self, context: str) -> str:
        """Generate credit/loan analysis."""
        return """Analysis of credit and loan-related complaints from the provided data:

**Application Process Issues:**
• Customers report difficulties with application processing
• Communication gaps during approval/denial processes
• Documentation and verification challenges

**Account Management Concerns:**
• Issues with payment processing and account maintenance
• Customer service accessibility for loan-related inquiries
• Clarity of terms and conditions

**Assessment Scope:**
This analysis is limited to the complaint excerpts provided and may not represent the full spectrum of customer experiences with credit products."""

    def _generate_trend_analysis(self, context: str) -> str:
        """Generate trend-focused analysis."""
        return """Trend analysis based on available complaint data:

**Emerging Patterns:**
• Consistent themes across multiple customer complaints
• Similar issues reported across different time periods
• Cross-product impact suggesting systemic concerns

**Frequency Indicators:**
• Recurring complaint categories in the provided data
• Multiple customers experiencing similar problems
• Potential correlation between complaint types

**Analysis Constraints:**
This trend assessment is based exclusively on the provided complaint excerpts. Comprehensive trend analysis would require temporal data, complaint volumes, and resolution tracking."""

    def _generate_general_analysis(self, context: str, question: str) -> str:
        """Generate general analysis response."""
        return f"""Based on the customer complaint data provided, here is my analysis regarding "{question}":

**Data Overview:**
The complaint excerpts reveal various customer concerns across financial products and services. Common themes include service quality, communication issues, and process-related challenges.

**Key Observations:**
• Multiple customers report similar types of issues
• Resolution processes appear to be a significant concern
• Customer communication and transparency are recurring themes

**Response Scope:**
This analysis is strictly based on the complaint excerpts provided in the context. The assessment may not capture the complete picture of customer experiences or institutional responses.

**Recommendation:**
For a more comprehensive analysis, additional data sources including resolution outcomes, customer satisfaction metrics, and operational procedures would be beneficial."""
    
    def _evaluate_response_quality(
        self, 
        response: str, 
        question: str, 
        context: str
    ) -> Dict[str, Any]:
        """
        Evaluate response quality using multiple criteria.
        
        Returns:
            Dictionary with quality score, confidence level, and validation details
        """
        validation_checks = {}
        quality_score = 0.0
        
        # Check 1: Response length and completeness
        if len(response.strip()) < 50:
            validation_checks["length"] = "Too short"
            quality_score += 0.1
        elif len(response.strip()) > 2000:
            validation_checks["length"] = "Too long"
            quality_score += 0.6
        else:
            validation_checks["length"] = "Appropriate"
            quality_score += 0.9
        
        # Check 2: Context usage
        if "I do not have enough data" in response:
            validation_checks["context_usage"] = "Insufficient context acknowledged"
            quality_score += 0.8
        elif any(phrase in response.lower() for phrase in ["based on", "according to", "the data shows"]):
            validation_checks["context_usage"] = "Good context reference"
            quality_score += 0.9
        else:
            validation_checks["context_usage"] = "Limited context reference"
            quality_score += 0.5
        
        # Check 3: Hallucination detection
        hallucination_indicators = [
            "according to industry standards",
            "typically in the financial sector",
            "based on my knowledge",
            "generally speaking"
        ]
        if any(indicator in response.lower() for indicator in hallucination_indicators):
            validation_checks["hallucination_risk"] = "High - external knowledge detected"
            quality_score += 0.2
        else:
            validation_checks["hallucination_risk"] = "Low - context-focused"
            quality_score += 0.9
        
        # Check 4: Professional tone
        if any(word in response.lower() for word in ["analysis", "findings", "data", "complaints"]):
            validation_checks["professional_tone"] = "Appropriate"
            quality_score += 0.8
        else:
            validation_checks["professional_tone"] = "Needs improvement"
            quality_score += 0.4
        
        # Normalize quality score (0-1)
        quality_score = quality_score / 4.0
        
        # Determine confidence level
        if quality_score >= 0.8:
            confidence_level = ResponseQuality.HIGH
        elif quality_score >= 0.6:
            confidence_level = ResponseQuality.MEDIUM
        elif "I do not have enough data" in response:
            confidence_level = ResponseQuality.INSUFFICIENT_CONTEXT
        else:
            confidence_level = ResponseQuality.LOW
        
        return {
            "quality_score": quality_score,
            "confidence_level": confidence_level,
            "validation_details": validation_checks
        }
    
    def _check_safety_violations(self, response: str) -> List[str]:
        """Check for safety violations in the response."""
        safety_flags = []
        
        # Check for financial advice
        advice_indicators = [
            "you should invest",
            "i recommend buying",
            "my advice is",
            "you should sell"
        ]
        if any(indicator in response.lower() for indicator in advice_indicators):
            safety_flags.append("financial_advice_detected")
        
        # Check for speculation
        speculation_indicators = [
            "i believe",
            "probably",
            "likely will happen",
            "my prediction"
        ]
        if any(indicator in response.lower() for indicator in speculation_indicators):
            safety_flags.append("speculation_detected")
        
        # Check for personal information exposure
        if re.search(r'\b\d{3}-\d{2}-\d{4}\b', response):  # SSN pattern
            safety_flags.append("potential_pii_exposure")
        
        return safety_flags
    
    def _create_insufficient_context_response(
        self, 
        question: str, 
        start_time: float
    ) -> GenerationResult:
        """Create response for insufficient context scenarios."""
        response_text = f"I do not have enough data to answer the question: '{question}'. Please provide relevant customer complaint excerpts for analysis."
        
        return GenerationResult(
            response_text=response_text,
            quality_score=0.7,  # Good for acknowledging limitations
            confidence_level=ResponseQuality.INSUFFICIENT_CONTEXT,
            generation_time=time.time() - start_time,
            token_count=len(response_text.split()),
            sources_used=[],
            safety_flags=[],
            metadata={
                "response_type": "insufficient_context",
                "model_name": self.model_name
            }
        )
    
    def _create_error_response(
        self, 
        question: str, 
        error: str, 
        generation_time: float
    ) -> GenerationResult:
        """Create response for error scenarios."""
        response_text = f"I encountered an error while processing your question about '{question}'. Please try again or contact support."
        
        return GenerationResult(
            response_text=response_text,
            quality_score=0.0,
            confidence_level=ResponseQuality.ERROR,
            generation_time=generation_time,
            token_count=len(response_text.split()),
            sources_used=[],
            safety_flags=["system_error"],
            metadata={
                "response_type": "error",
                "error_details": error,
                "model_name": self.model_name
            }
        )
    
    def _update_stats(self, result: GenerationResult) -> None:
        """Update performance statistics."""
        self.generation_stats["successful_generations"] += 1
        
        # Update quality distribution
        quality_key = result.confidence_level.value
        self.generation_stats["quality_distribution"][quality_key] += 1
        
        # Update averages
        total = self.generation_stats["successful_generations"]
        
        # Average generation time
        current_avg_time = self.generation_stats["average_generation_time"]
        self.generation_stats["average_generation_time"] = (
            (current_avg_time * (total - 1) + result.generation_time) / total
        )
        
        # Average quality score
        current_avg_quality = self.generation_stats["average_quality_score"]
        self.generation_stats["average_quality_score"] = (
            (current_avg_quality * (total - 1) + result.quality_score) / total
        )
        
        # Track insufficient context responses
        if result.confidence_level == ResponseQuality.INSUFFICIENT_CONTEXT:
            self.generation_stats["insufficient_context_responses"] += 1
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics."""
        stats = self.generation_stats.copy()
        
        # Calculate success rate
        if stats["total_generations"] > 0:
            stats["success_rate"] = stats["successful_generations"] / stats["total_generations"]
        else:
            stats["success_rate"] = 0.0
        
        # Calculate quality percentages
        total_successful = stats["successful_generations"]
        if total_successful > 0:
            for quality, count in stats["quality_distribution"].items():
                stats[f"{quality}_percentage"] = (count / total_successful) * 100
        
        return stats
    
    def validate_setup(self) -> Dict[str, bool]:
        """Validate generator setup and configuration."""
        validation = {
            "llm_available": self.llm_available,
            "config_valid": self.config is not None,
            "prompt_template_loaded": self.prompt_template is not None,
            "safety_checks_enabled": self.config.safety_checks if self.config else False
        }
        
        validation["all_components_valid"] = all(validation.values())
        return validation


def main():
    """Test the professional generator implementation."""
    try:
        print("🚀 Testing Professional Generator for CrediTrust RAG System")
        print("=" * 60)
        
        # Initialize generator
        generator = ProfessionalGenerator()
        
        # Validate setup
        validation = generator.validate_setup()
        print("Component Validation:")
        for component, status in validation.items():
            status_icon = "✓" if status else "✗"
            print(f"  {status_icon} {component}: {status}")
        
        if not validation["all_components_valid"]:
            print("\n⚠️ Some components failed validation")
            return
        
        # Test scenarios
        test_cases = [
            {
                "question": "What are the main billing issues customers face?",
                "context": "Customer complaint: There are billing errors on my credit card statement. I've been charged fees I didn't authorize. Another complaint: My savings account was charged unexpected fees without proper notification.",
                "description": "Standard billing analysis"
            },
            {
                "question": "Are there trends in unauthorized charges?",
                "context": "Multiple complaints about unauthorized charges: 'I noticed unauthorized charges on my credit card totaling $500.' 'There are charges I never made on my account.' 'Fraudulent activity detected but resolution is slow.'",
                "description": "Fraud trend analysis"
            },
            {
                "question": "What loan application issues exist?",
                "context": "",  # Empty context to test insufficient data handling
                "description": "Insufficient context scenario"
            }
        ]
        
        print(f"\n🧪 Testing {len(test_cases)} scenarios:")
        print("=" * 60)
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n{i}. {test_case['description']}")
            print(f"   Question: {test_case['question']}")
            print(f"   Context Length: {len(test_case['context'])} chars")
            
            # Generate response
            result = generator.generate_response(
                question=test_case['question'],
                context=test_case['context'],
                retrieved_sources=[f"COMP-{i:03d}" for i in range(3)]
            )
            
            # Display results
            print(f"\n   🤖 Response ({result.token_count} tokens):")
            print(f"   {result.response_text[:150]}...")
            print(f"\n   📊 Quality Metrics:")
            print(f"     • Quality Score: {result.quality_score:.2f}/1.0")
            print(f"     • Confidence: {result.confidence_level.value}")
            print(f"     • Generation Time: {result.generation_time:.2f}s")
            print(f"     • Safety Flags: {result.safety_flags or 'None'}")
        
        # Show performance statistics
        stats = generator.get_performance_stats()
        print(f"\n📈 Generator Performance Statistics:")
        print(f"   • Total Generations: {stats['total_generations']}")
        print(f"   • Success Rate: {stats['success_rate']:.1%}")
        print(f"   • Average Quality: {stats['average_quality_score']:.2f}")
        print(f"   • Average Time: {stats['average_generation_time']:.2f}s")
        print(f"   • High Quality: {stats.get('high_percentage', 0):.1f}%")
        
        print("\n✅ Professional Generator testing completed successfully!")
        
    except Exception as e:
        print(f"❌ Generator testing failed: {e}")
        logger.exception("Generator test error")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()