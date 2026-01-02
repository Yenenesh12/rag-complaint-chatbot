"""
Simplified Text Processing Module for RAG Pipeline
Handles text chunking without heavy dependencies.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path
import json
import re

logger = logging.getLogger(__name__)

class SimpleTextChunker:
    """
    Simple text chunking for complaint narratives.
    """
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Character overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Separators for splitting
        self.separators = [
            "\n\n",  # Paragraph breaks
            "\n",    # Line breaks
            ". ",    # Sentence endings
            "! ",    # Exclamation sentences
            "? ",    # Question sentences
            "; ",    # Semicolon breaks
            ", ",    # Comma breaks
            " ",     # Word breaks
        ]
    
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks using simple logic."""
        if not text or len(text.strip()) == 0:
            return []
        
        # Start with the full text
        chunks = [text]
        
        # Split by each separator in order
        for separator in self.separators:
            new_chunks = []
            for chunk in chunks:
                if len(chunk) <= self.chunk_size:
                    new_chunks.append(chunk)
                else:
                    # Split by separator
                    parts = chunk.split(separator)
                    current_chunk = ""
                    
                    for part in parts:
                        # If adding this part would exceed chunk size
                        if len(current_chunk) + len(separator) + len(part) > self.chunk_size:
                            if current_chunk:
                                new_chunks.append(current_chunk.strip())
                                # Start new chunk with overlap
                                overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk
                                current_chunk = overlap_text + separator + part
                            else:
                                current_chunk = part
                        else:
                            if current_chunk:
                                current_chunk += separator + part
                            else:
                                current_chunk = part
                    
                    if current_chunk:
                        new_chunks.append(current_chunk.strip())
            
            chunks = new_chunks
            
            # If all chunks are small enough, break
            if all(len(chunk) <= self.chunk_size for chunk in chunks):
                break
        
        # Filter out empty chunks
        return [chunk for chunk in chunks if chunk.strip()]
    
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
        
        chunks = self.split_text(text)
        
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


class SimpleStratifiedSampler:
    """
    Simple stratified sampling for balanced representation.
    """
    
    def __init__(self, random_state: int = 42):
        """Initialize the sampler."""
        self.random_state = random_state
        np.random.seed(random_state)
    
    def create_stratified_sample(
        self, 
        df: pd.DataFrame, 
        target_size: int = 3000,
        stratify_column: str = 'Product_Standardized',
        min_samples_per_category: int = 100
    ) -> pd.DataFrame:
        """
        Create stratified sample ensuring proportional representation.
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


class SimpleComplaintTextProcessor:
    """
    Simple text processing pipeline for complaint data.
    """
    
    def __init__(
        self, 
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        sample_size: int = 3000
    ):
        """Initialize the text processor."""
        self.chunker = SimpleTextChunker(chunk_size, chunk_overlap)
        self.sampler = SimpleStratifiedSampler()
        self.sample_size = sample_size
        
    def process_complaints(
        self, 
        df: pd.DataFrame,
        text_column: str = 'cleaned_narrative'
    ) -> Tuple[pd.DataFrame, List[Dict]]:
        """
        Complete processing pipeline: sampling and chunking.
        """
        logger.info("Starting complaint text processing pipeline...")
        
        # Create stratified sample
        sample_df = self.sampler.create_stratified_sample(
            df, target_size=self.sample_size
        )
        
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
    processor = SimpleComplaintTextProcessor()
    
    # Process complaints
    sample_df, chunks = processor.process_complaints(df)
    
    # Save sample and chunks
    sample_df.to_csv("dataprocessed/stratified_sample.csv", index=False)
    
    chunks_df = pd.DataFrame(chunks)
    chunks_df.to_csv("dataprocessed/text_chunks.csv", index=False)
    
    logger.info("Text processing pipeline completed successfully!")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()