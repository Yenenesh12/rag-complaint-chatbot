"""
Text Processing Module for RAG Pipeline
Handles text chunking and preprocessing for embedding generation.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)

class TextChunker:
    """
    Advanced text chunking for complaint narratives.
    Optimized for semantic coherence and embedding quality.
    """
    
    def __init__(
        self, 
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None
    ):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Character overlap between chunks
            separators: Custom separators for splitting
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Optimized separators for complaint text
        if separators is None:
            self.separators = [
                "\n\n",  # Paragraph breaks
                "\n",    # Line breaks
                ". ",    # Sentence endings
                "! ",    # Exclamation sentences
                "? ",    # Question sentences
                "; ",    # Semicolon breaks
                ", ",    # Comma breaks
                " ",     # Word breaks
                ""       # Character breaks (fallback)
            ]
        else:
            self.separators = separators
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False
        )
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """
        Split text into semantically coherent chunks.
        
        Args:
            text: Input text to chunk
            metadata: Additional metadata to attach to chunks
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        if not text or len(text.strip()) == 0:
            return []
        
        chunks = self.splitter.split_text(text)
        
        chunk_objects = []
        for i, chunk in enumerate(chunks):
            chunk_obj = {
                'text': chunk.strip(),
                'chunk_index': i,
                'chunk_length': len(chunk),
                'total_chunks': len(chunks)
            }
            
            # Add original metadata
            if metadata:
                chunk_obj.update(metadata)
            
            chunk_objects.append(chunk_obj)
        
        return chunk_objects
    
    def optimize_chunking_parameters(
        self, 
        sample_texts: List[str], 
        target_chunk_count: int = 3
    ) -> Tuple[int, int]:
        """
        Optimize chunking parameters based on sample texts.
        
        Args:
            sample_texts: Sample texts for optimization
            target_chunk_count: Target average chunks per text
            
        Returns:
            Optimized (chunk_size, chunk_overlap)
        """
        logger.info("Optimizing chunking parameters...")
        
        best_params = (self.chunk_size, self.chunk_overlap)
        best_score = float('inf')
        
        # Test different parameter combinations
        chunk_sizes = [256, 384, 512, 768, 1024]
        overlap_ratios = [0.1, 0.15, 0.2, 0.25]
        
        for chunk_size in chunk_sizes:
            for overlap_ratio in overlap_ratios:
                chunk_overlap = int(chunk_size * overlap_ratio)
                
                # Create temporary splitter
                temp_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    separators=self.separators
                )
                
                # Calculate average chunks per text
                chunk_counts = []
                for text in sample_texts[:100]:  # Use sample for efficiency
                    chunks = temp_splitter.split_text(text)
                    chunk_counts.append(len(chunks))
                
                avg_chunks = np.mean(chunk_counts)
                score = abs(avg_chunks - target_chunk_count)
                
                if score < best_score:
                    best_score = score
                    best_params = (chunk_size, chunk_overlap)
        
        logger.info(f"Optimal parameters: chunk_size={best_params[0]}, chunk_overlap={best_params[1]}")
        return best_params


class StratifiedSampler:
    """
    Stratified sampling for balanced representation across product categories.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the stratified sampler.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
    
    def create_stratified_sample(
        self, 
        df: pd.DataFrame, 
        target_size: int = 12000,
        stratify_column: str = 'Product_Standardized',
        min_samples_per_category: int = 100
    ) -> pd.DataFrame:
        """
        Create stratified sample ensuring proportional representation.
        
        Args:
            df: Input DataFrame
            target_size: Target sample size
            stratify_column: Column to stratify on
            min_samples_per_category: Minimum samples per category
            
        Returns:
            Stratified sample DataFrame
        """
        logger.info(f"Creating stratified sample of {target_size} records...")
        
        # Get category counts
        category_counts = df[stratify_column].value_counts()
        total_records = len(df)
        
        # Calculate proportional sample sizes
        sample_sizes = {}
        remaining_size = target_size
        
        for category, count in category_counts.items():
            proportion = count / total_records
            proposed_size = int(target_size * proportion)
            
            # Ensure minimum samples per category
            sample_size = max(proposed_size, min_samples_per_category)
            sample_size = min(sample_size, count)  # Can't sample more than available
            
            sample_sizes[category] = sample_size
            remaining_size -= sample_size
        
        # Distribute any remaining samples proportionally
        if remaining_size > 0:
            for category in category_counts.index:
                if remaining_size <= 0:
                    break
                
                available = category_counts[category] - sample_sizes[category]
                if available > 0:
                    additional = min(remaining_size, available)
                    sample_sizes[category] += additional
                    remaining_size -= additional
        
        # Create stratified sample
        sampled_dfs = []
        for category, sample_size in sample_sizes.items():
            category_df = df[df[stratify_column] == category]
            if len(category_df) >= sample_size:
                sampled_category = category_df.sample(
                    n=sample_size, 
                    random_state=self.random_state
                )
            else:
                sampled_category = category_df  # Use all available
            
            sampled_dfs.append(sampled_category)
        
        stratified_sample = pd.concat(sampled_dfs, ignore_index=True)
        
        # Log sampling results
        logger.info("Sampling results:")
        for category, size in sample_sizes.items():
            original_count = category_counts[category]
            percentage = (size / original_count) * 100
            logger.info(f"  {category}: {size:,} samples ({percentage:.1f}% of original)")
        
        logger.info(f"Total sample size: {len(stratified_sample):,}")
        
        return stratified_sample
    
    def validate_sample_distribution(
        self, 
        original_df: pd.DataFrame, 
        sample_df: pd.DataFrame,
        stratify_column: str = 'Product_Standardized'
    ) -> Dict:
        """
        Validate that sample maintains proportional distribution.
        
        Args:
            original_df: Original DataFrame
            sample_df: Sampled DataFrame
            stratify_column: Column used for stratification
            
        Returns:
            Validation results dictionary
        """
        original_dist = original_df[stratify_column].value_counts(normalize=True)
        sample_dist = sample_df[stratify_column].value_counts(normalize=True)
        
        validation_results = {
            'original_distribution': original_dist.to_dict(),
            'sample_distribution': sample_dist.to_dict(),
            'distribution_differences': {},
            'max_difference': 0,
            'is_representative': True
        }
        
        # Calculate distribution differences
        for category in original_dist.index:
            if category in sample_dist.index:
                diff = abs(original_dist[category] - sample_dist[category])
                validation_results['distribution_differences'][category] = diff
                validation_results['max_difference'] = max(
                    validation_results['max_difference'], diff
                )
        
        # Check if sample is representative (max difference < 5%)
        if validation_results['max_difference'] > 0.05:
            validation_results['is_representative'] = False
            logger.warning(f"Sample may not be representative. Max difference: {validation_results['max_difference']:.3f}")
        else:
            logger.info(f"Sample is representative. Max difference: {validation_results['max_difference']:.3f}")
        
        return validation_results


class ComplaintTextProcessor:
    """
    Main text processing pipeline for complaint data.
    """
    
    def __init__(
        self, 
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        sample_size: int = 12000
    ):
        """
        Initialize the text processor.
        
        Args:
            chunk_size: Characters per chunk
            chunk_overlap: Overlap between chunks
            sample_size: Target sample size
        """
        self.chunker = TextChunker(chunk_size, chunk_overlap)
        self.sampler = StratifiedSampler()
        self.sample_size = sample_size
        
    def process_complaints(
        self, 
        df: pd.DataFrame,
        text_column: str = 'cleaned_narrative'
    ) -> Tuple[pd.DataFrame, List[Dict]]:
        """
        Complete processing pipeline: sampling and chunking.
        
        Args:
            df: Input DataFrame with cleaned complaints
            text_column: Column containing cleaned text
            
        Returns:
            Tuple of (sampled_df, chunk_list)
        """
        logger.info("Starting complaint text processing pipeline...")
        
        # Create stratified sample
        sample_df = self.sampler.create_stratified_sample(
            df, target_size=self.sample_size
        )
        
        # Validate sample
        validation = self.sampler.validate_sample_distribution(df, sample_df)
        
        # Process chunks
        all_chunks = []
        for idx, row in sample_df.iterrows():
            text = row[text_column]
            
            # Create metadata for each chunk
            metadata = {
                'complaint_id': row.get('Complaint ID', idx),
                'product': row.get('Product_Standardized', 'Unknown'),
                'date_received': row.get('Date received', None),
                'state': row.get('State', None),
                'company': row.get('Company', None),
                'issue': row.get('Issue', None),
                'sub_issue': row.get('Sub-issue', None),
                'original_index': idx
            }
            
            # Generate chunks
            chunks = self.chunker.chunk_text(text, metadata)
            all_chunks.extend(chunks)
        
        logger.info(f"Generated {len(all_chunks)} chunks from {len(sample_df)} complaints")
        
        # Save processing metadata
        processing_metadata = {
            'sample_size': len(sample_df),
            'total_chunks': len(all_chunks),
            'avg_chunks_per_complaint': len(all_chunks) / len(sample_df),
            'chunk_size': self.chunker.chunk_size,
            'chunk_overlap': self.chunker.chunk_overlap,
            'validation_results': validation
        }
        
        # Save metadata
        metadata_path = Path("dataprocessed/chunking_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(processing_metadata, f, indent=2, default=str)
        
        return sample_df, all_chunks


def main():
    """Main execution for text processing pipeline."""
    # Load processed data
    df = pd.read_csv("dataprocessed/filtered_complaints.csv")
    
    # Initialize processor
    processor = ComplaintTextProcessor()
    
    # Process complaints
    sample_df, chunks = processor.process_complaints(df)
    
    # Save sample and chunks
    sample_df.to_csv("dataprocessed/stratified_sample.csv", index=False)
    
    chunks_df = pd.DataFrame(chunks)
    chunks_df.to_csv("dataprocessed/text_chunks.csv", index=False)
    
    logger.info("Text processing pipeline completed successfully!")


if __name__ == "__main__":
    main()