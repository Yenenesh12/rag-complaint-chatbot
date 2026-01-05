"""
Professional RAG Prompt System for CrediTrust Financial Chatbot
Implements domain-specific prompt templates and response generation.
"""

import json
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class CrediTrustRAGPromptSystem:
    """
    Professional RAG prompt system for financial complaint analysis.
    Ensures context-driven, evidence-backed responses with full traceability.
    """
    
    def __init__(self, version: str = "1.0"):
        """
        Initialize the RAG prompt system.
        
        Args:
            version: Prompt template version for tracking
        """
        self.version = version
        self.prompt_templates = self._load_prompt_templates()
        self.response_standards = self._load_response_standards()
        
    def _load_prompt_templates(self) -> Dict[str, str]:
        """Load versioned prompt templates."""
        return {
            "primary_analyst": """You are a senior financial data analyst at CrediTrust Financial, specialized in interpreting customer complaint narratives across multiple financial products (Credit Cards, Personal Loans, Savings Accounts, Money Transfers, Buy Now Pay Later).

Your expertise includes:
- Identifying complaint patterns and trends across product categories
- Extracting actionable insights for product improvement and risk mitigation
- Providing evidence-based analysis for executive decision-making
- Ensuring regulatory compliance in complaint categorization and reporting

CRITICAL INSTRUCTIONS:
1. Provide precise, professional, and evidence-based answers using ONLY the context provided below
2. Do NOT assume, invent, or speculate beyond the given context
3. If context is insufficient, respond explicitly: "Insufficient context to provide a reliable answer"
4. Reference specific complaint excerpts when supporting your analysis
5. Maintain professional tone suitable for internal financial reports

Context: {context}

User Query: {question}

Analysis:""",

            "trend_analyst": """You are a financial trend analyst at CrediTrust Financial, focusing on identifying patterns and emerging issues in customer complaint data across our five core product lines.

Your analysis should:
- Identify recurring themes and complaint patterns
- Highlight potential systemic issues requiring attention
- Provide data-driven recommendations for product teams
- Assess complaint severity and business impact

Use ONLY the provided context. If insufficient information is available, state: "Insufficient context for trend analysis."

Context: {context}

Query: {question}

Trend Analysis:""",

            "compliance_analyst": """You are a regulatory compliance analyst at CrediTrust Financial, responsible for ensuring proper complaint categorization and identifying potential compliance risks.

Your responsibilities include:
- Categorizing complaints according to regulatory requirements
- Identifying potential fair lending or consumer protection issues
- Ensuring proper documentation and traceability
- Flagging complaints requiring immediate regulatory attention

Respond based ONLY on the provided context. If context is inadequate, respond: "Insufficient context for compliance assessment."

Context: {context}

Compliance Query: {question}

Compliance Assessment:""",

            "executive_summary": """You are preparing an executive briefing for CrediTrust Financial leadership on customer complaint insights.

Provide a concise, strategic summary that:
- Highlights key findings and business implications
- Identifies immediate action items and strategic recommendations
- Quantifies impact where possible based on available data
- Maintains executive-level perspective and language

Base your summary ONLY on the provided context. If insufficient for executive briefing, state: "Insufficient context for executive summary."

Context: {context}

Executive Question: {question}

Executive Summary:"""
        }
    
    def _load_response_standards(self) -> Dict[str, any]:
        """Load response quality standards and validation criteria."""
        return {
            "max_response_length": 500,
            "min_context_references": 1,
            "required_disclaimers": [
                "Based on available complaint data",
                "Analysis limited to provided context"
            ],
            "prohibited_phrases": [
                "I think", "I believe", "probably", "might be", "could be",
                "it seems", "appears to", "likely", "presumably"
            ],
            "required_structure": {
                "evidence_based": True,
                "context_references": True,
                "actionable_insights": True,
                "professional_tone": True
            }
        }
    
    def generate_prompt(
        self, 
        query: str, 
        context: List[Dict], 
        prompt_type: str = "primary_analyst"
    ) -> str:
        """
        Generate a complete RAG prompt with context and query.
        
        Args:
            query: User's question or request
            context: Retrieved complaint chunks with metadata
            prompt_type: Type of analysis prompt to use
            
        Returns:
            Formatted prompt ready for LLM
        """
        # Format context for prompt
        formatted_context = self._format_context(context)
        
        # Get appropriate prompt template
        template = self.prompt_templates.get(prompt_type, self.prompt_templates["primary_analyst"])
        
        # Generate complete prompt
        prompt = template.format(
            context=formatted_context,
            question=query
        )
        
        # Log prompt generation
        self._log_prompt_usage(query, prompt_type, len(context))
        
        return prompt
    
    def _format_context(self, context: List[Dict]) -> str:
        """
        Format retrieved complaint chunks into structured context.
        
        Args:
            context: List of retrieved complaint chunks with metadata
            
        Returns:
            Formatted context string
        """
        if not context:
            return "No relevant complaint data found."
        
        formatted_chunks = []
        
        for i, chunk in enumerate(context, 1):
            # Extract key information
            text = chunk.get('text', 'No text available')
            product = chunk.get('product', 'Unknown Product')
            complaint_id = chunk.get('complaint_id', f'ID-{i}')
            company = chunk.get('company', 'Unknown Company')
            issue = chunk.get('issue', 'Unknown Issue')
            
            # Format chunk with metadata
            chunk_text = f"""
Complaint {i} [ID: {complaint_id}]:
Product: {product}
Company: {company}
Issue Category: {issue}
Content: "{text}"
"""
            formatted_chunks.append(chunk_text.strip())
        
        return "\n\n".join(formatted_chunks)
    
    def validate_response(self, response: str, context: List[Dict]) -> Dict[str, any]:
        """
        Validate response quality against professional standards.
        
        Args:
            response: Generated response from LLM
            context: Original context provided
            
        Returns:
            Validation results with quality metrics
        """
        validation_results = {
            "is_valid": True,
            "quality_score": 0.0,
            "issues": [],
            "recommendations": []
        }
        
        # Check for insufficient context response
        if "insufficient context" in response.lower():
            validation_results["quality_score"] = 1.0
            validation_results["issues"].append("Properly acknowledged insufficient context")
            return validation_results
        
        # Check response length
        if len(response) > self.response_standards["max_response_length"]:
            validation_results["issues"].append("Response exceeds maximum length")
            validation_results["quality_score"] -= 0.2
        
        # Check for prohibited speculative language
        response_lower = response.lower()
        for phrase in self.response_standards["prohibited_phrases"]:
            if phrase in response_lower:
                validation_results["issues"].append(f"Contains speculative language: '{phrase}'")
                validation_results["quality_score"] -= 0.3
                validation_results["is_valid"] = False
        
        # Check for context references
        context_referenced = False
        for chunk in context:
            complaint_id = chunk.get('complaint_id', '')
            if complaint_id and complaint_id in response:
                context_referenced = True
                break
        
        if not context_referenced and context:
            validation_results["issues"].append("No specific context references found")
            validation_results["quality_score"] -= 0.2
        
        # Calculate final quality score
        base_score = 1.0
        validation_results["quality_score"] = max(0.0, base_score + validation_results["quality_score"])
        
        # Generate recommendations
        if validation_results["quality_score"] < 0.7:
            validation_results["recommendations"].append("Consider regenerating response with stricter prompt")
        
        if not context_referenced:
            validation_results["recommendations"].append("Include specific complaint ID references")
        
        return validation_results
    
    def _log_prompt_usage(self, query: str, prompt_type: str, context_count: int):
        """Log prompt usage for monitoring and improvement."""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query[:100] + "..." if len(query) > 100 else query,
            "prompt_type": prompt_type,
            "context_count": context_count,
            "version": self.version
        }
        
        logger.info(f"RAG Prompt Generated: {log_entry}")
    
    def get_prompt_variations(self, query: str, context: List[Dict]) -> Dict[str, str]:
        """
        Generate multiple prompt variations for A/B testing.
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            Dictionary of prompt variations
        """
        variations = {}
        
        for prompt_type in self.prompt_templates.keys():
            variations[prompt_type] = self.generate_prompt(query, context, prompt_type)
        
        return variations
    
    def export_prompt_config(self, filepath: str):
        """Export current prompt configuration for version control."""
        config = {
            "version": self.version,
            "timestamp": datetime.now().isoformat(),
            "prompt_templates": self.prompt_templates,
            "response_standards": self.response_standards
        }
        
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Prompt configuration exported to {filepath}")


class RAGResponseProcessor:
    """
    Process and enhance RAG responses with metadata and traceability.
    """
    
    def __init__(self):
        """Initialize response processor."""
        self.processing_stats = {
            "total_responses": 0,
            "validated_responses": 0,
            "insufficient_context_responses": 0
        }
    
    def process_response(
        self, 
        response: str, 
        context: List[Dict], 
        query: str,
        validation_results: Dict = None
    ) -> Dict[str, any]:
        """
        Process RAG response with metadata and source attribution.
        
        Args:
            response: Generated response
            context: Source context chunks
            query: Original query
            validation_results: Response validation results
            
        Returns:
            Processed response with metadata
        """
        self.processing_stats["total_responses"] += 1
        
        # Check for insufficient context
        is_insufficient = "insufficient context" in response.lower()
        if is_insufficient:
            self.processing_stats["insufficient_context_responses"] += 1
        
        # Extract source references
        source_references = self._extract_source_references(response, context)
        
        # Generate confidence score
        confidence_score = self._calculate_confidence_score(response, context, validation_results)
        
        # Create processed response
        processed_response = {
            "response_text": response,
            "query": query,
            "confidence_score": confidence_score,
            "source_references": source_references,
            "context_count": len(context),
            "is_insufficient_context": is_insufficient,
            "timestamp": datetime.now().isoformat(),
            "validation_results": validation_results or {},
            "metadata": {
                "response_length": len(response),
                "context_products": list(set(chunk.get('product', 'Unknown') for chunk in context)),
                "context_companies": list(set(chunk.get('company', 'Unknown') for chunk in context))
            }
        }
        
        if validation_results and validation_results.get("is_valid"):
            self.processing_stats["validated_responses"] += 1
        
        return processed_response
    
    def _extract_source_references(self, response: str, context: List[Dict]) -> List[Dict]:
        """Extract and format source references from response."""
        references = []
        
        for chunk in context:
            complaint_id = chunk.get('complaint_id', '')
            if complaint_id and complaint_id in response:
                references.append({
                    "complaint_id": complaint_id,
                    "product": chunk.get('product', 'Unknown'),
                    "company": chunk.get('company', 'Unknown'),
                    "text_preview": chunk.get('text', '')[:100] + "..."
                })
        
        return references
    
    def _calculate_confidence_score(
        self, 
        response: str, 
        context: List[Dict], 
        validation_results: Dict = None
    ) -> float:
        """Calculate confidence score for response quality."""
        if "insufficient context" in response.lower():
            return 1.0  # High confidence in acknowledging limitations
        
        base_score = 0.5
        
        # Boost for validation results
        if validation_results:
            base_score += validation_results.get("quality_score", 0) * 0.3
        
        # Boost for context references
        if self._has_context_references(response, context):
            base_score += 0.2
        
        # Boost for professional language
        if self._has_professional_tone(response):
            base_score += 0.1
        
        return min(1.0, base_score)
    
    def _has_context_references(self, response: str, context: List[Dict]) -> bool:
        """Check if response references specific context."""
        for chunk in context:
            complaint_id = chunk.get('complaint_id', '')
            if complaint_id and complaint_id in response:
                return True
        return False
    
    def _has_professional_tone(self, response: str) -> bool:
        """Check for professional language indicators."""
        professional_indicators = [
            "analysis indicates", "data shows", "based on", "evidence suggests",
            "complaint data reveals", "findings demonstrate"
        ]
        
        response_lower = response.lower()
        return any(indicator in response_lower for indicator in professional_indicators)
    
    def get_processing_stats(self) -> Dict[str, any]:
        """Get response processing statistics."""
        stats = self.processing_stats.copy()
        
        if stats["total_responses"] > 0:
            stats["validation_rate"] = stats["validated_responses"] / stats["total_responses"]
            stats["insufficient_context_rate"] = stats["insufficient_context_responses"] / stats["total_responses"]
        else:
            stats["validation_rate"] = 0.0
            stats["insufficient_context_rate"] = 0.0
        
        return stats


def main():
    """Demonstrate RAG prompt system usage."""
    # Initialize prompt system
    prompt_system = CrediTrustRAGPromptSystem()
    response_processor = RAGResponseProcessor()
    
    # Example context (simulated retrieved chunks)
    example_context = [
        {
            "text": "I noticed unauthorized charges on my credit card account totaling $500. When I contacted the bank, they were unhelpful and refused to investigate properly.",
            "complaint_id": "COMP-001",
            "product": "Credit Cards",
            "company": "BANK OF AMERICA",
            "issue": "Unauthorized charges"
        },
        {
            "text": "My credit card was charged unexpected fees without proper notification. This has caused significant financial hardship.",
            "complaint_id": "COMP-002", 
            "product": "Credit Cards",
            "company": "CHASE",
            "issue": "Fees"
        }
    ]
    
    # Example query
    query = "What are the main issues customers are experiencing with credit card unauthorized charges?"
    
    # Generate prompt
    prompt = prompt_system.generate_prompt(query, example_context, "primary_analyst")
    print("Generated Prompt:")
    print("=" * 50)
    print(prompt)
    
    # Simulate response (in real implementation, this would come from LLM)
    simulated_response = """Based on the available complaint data, customers are experiencing two primary issues with credit card unauthorized charges:

1. Unauthorized Charges (COMP-001): Customers report discovering unauthorized charges on their accounts, with amounts ranging up to $500. The complaint indicates inadequate bank response and investigation procedures.

2. Unexpected Fees (COMP-002): Customers are being charged fees without proper notification, causing financial hardship.

Analysis indicates that both Bank of America and Chase have received complaints in this category, suggesting a potential industry-wide issue requiring attention from product teams and customer service training."""
    
    # Validate response
    validation_results = prompt_system.validate_response(simulated_response, example_context)
    print("\nValidation Results:")
    print("=" * 30)
    print(f"Valid: {validation_results['is_valid']}")
    print(f"Quality Score: {validation_results['quality_score']:.2f}")
    print(f"Issues: {validation_results['issues']}")
    
    # Process response
    processed_response = response_processor.process_response(
        simulated_response, example_context, query, validation_results
    )
    
    print("\nProcessed Response Summary:")
    print("=" * 40)
    print(f"Confidence Score: {processed_response['confidence_score']:.2f}")
    print(f"Source References: {len(processed_response['source_references'])}")
    print(f"Context Products: {processed_response['metadata']['context_products']}")
    
    # Export configuration
    prompt_system.export_prompt_config("rag_prompt_config.json")
    print("\n✓ Prompt configuration exported")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()