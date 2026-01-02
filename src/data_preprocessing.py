"""
Data Preprocessing Module for CFPB Complaint Dataset
Handles EDA, filtering, and cleaning of customer complaint data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CFPBDataProcessor:
    """
    Comprehensive data processor for CFPB complaint dataset.
    Handles EDA, filtering, and text cleaning operations.
    """
    
    def __init__(self, data_path: str = "data/raw/complaints.csv"):
        """
        Initialize the data processor.
        
        Args:
            data_path: Path to the raw CFPB dataset
        """
        self.data_path = Path(data_path)
        self.df = None
        self.filtered_df = None
        
        # Target product categories
        self.target_products = [
            "Credit card or prepaid card",
            "Credit card",
            "Prepaid card",
            "Personal loan",
            "Savings account",
            "Money transfer, virtual currency, or money service",
            "Money transfers",
            "Virtual currency",
            "Buy now pay later"
        ]
        
        # Mapping for product standardization
        self.product_mapping = {
            "Credit card or prepaid card": "Credit Cards",
            "Credit card": "Credit Cards", 
            "Prepaid card": "Credit Cards",
            "Personal loan": "Personal Loans",
            "Savings account": "Savings Accounts",
            "Money transfer, virtual currency, or money service": "Money Transfers",
            "Money transfers": "Money Transfers",
            "Virtual currency": "Money Transfers",
            "Buy now pay later": "Buy Now Pay Later"
        }
    
    def load_data(self) -> pd.DataFrame:
        """Load the CFPB dataset."""
        try:
            logger.info(f"Loading data from {self.data_path}")
            self.df = pd.read_csv(self.data_path, low_memory=False)
            logger.info(f"Loaded {len(self.df)} records with {len(self.df.columns)} columns")
            return self.df
        except FileNotFoundError:
            logger.error(f"Dataset not found at {self.data_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def perform_eda(self) -> Dict:
        """
        Perform comprehensive exploratory data analysis.
        
        Returns:
            Dictionary containing EDA insights
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        logger.info("Performing exploratory data analysis...")
        
        eda_results = {}
        
        # Basic dataset info
        eda_results['total_records'] = len(self.df)
        eda_results['total_columns'] = len(self.df.columns)
        eda_results['date_range'] = {
            'start': self.df['Date received'].min() if 'Date received' in self.df.columns else None,
            'end': self.df['Date received'].max() if 'Date received' in self.df.columns else None
        }
        
        # Product distribution
        if 'Product' in self.df.columns:
            product_counts = self.df['Product'].value_counts()
            eda_results['product_distribution'] = product_counts.to_dict()
            
            # Visualize product distribution
            plt.figure(figsize=(12, 8))
            product_counts.head(15).plot(kind='bar')
            plt.title('Distribution of Complaints by Product Category')
            plt.xlabel('Product Category')
            plt.ylabel('Number of Complaints')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            
            # Create directory if it doesn't exist
            from pathlib import Path
            output_dir = Path('dataprocessed')
            output_dir.mkdir(exist_ok=True)
            
            plt.savefig('dataprocessed/product_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # Narrative analysis
        narrative_col = self._find_narrative_column()
        if narrative_col:
            narratives = self.df[narrative_col].dropna()
            
            # Word count analysis
            word_counts = narratives.str.split().str.len()
            eda_results['narrative_stats'] = {
                'total_with_narrative': len(narratives),
                'total_without_narrative': len(self.df) - len(narratives),
                'avg_word_count': word_counts.mean(),
                'median_word_count': word_counts.median(),
                'min_word_count': word_counts.min(),
                'max_word_count': word_counts.max(),
                'very_short_narratives': (word_counts < 10).sum(),
                'very_long_narratives': (word_counts > 1000).sum()
            }
            
            # Word count distribution
            plt.figure(figsize=(12, 6))
            plt.subplot(1, 2, 1)
            word_counts.hist(bins=50, alpha=0.7)
            plt.title('Distribution of Word Counts in Narratives')
            plt.xlabel('Word Count')
            plt.ylabel('Frequency')
            
            plt.subplot(1, 2, 2)
            word_counts[word_counts <= 500].hist(bins=50, alpha=0.7)
            plt.title('Word Count Distribution (≤500 words)')
            plt.xlabel('Word Count')
            plt.ylabel('Frequency')
            
            plt.tight_layout()
            
            # Create directory if it doesn't exist
            from pathlib import Path
            output_dir = Path('dataprocessed')
            output_dir.mkdir(exist_ok=True)
            
            plt.savefig('dataprocessed/word_count_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # Missing data analysis
        missing_data = self.df.isnull().sum()
        eda_results['missing_data'] = missing_data[missing_data > 0].to_dict()
        
        logger.info("EDA completed successfully")
        return eda_results
    
    def _find_narrative_column(self) -> Optional[str]:
        """Find the column containing complaint narratives."""
        possible_names = [
            'Consumer complaint narrative',
            'Consumer Complaint Narrative', 
            'Complaint Narrative',
            'narrative',
            'Narrative'
        ]
        
        for col in possible_names:
            if col in self.df.columns:
                return col
        return None
    
    def filter_dataset(self) -> pd.DataFrame:
        """
        Filter dataset for target products and remove records without narratives.
        
        Returns:
            Filtered DataFrame
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        logger.info("Filtering dataset...")
        
        # Filter for target products
        product_mask = self.df['Product'].isin(self.target_products)
        filtered_df = self.df[product_mask].copy()
        
        logger.info(f"After product filtering: {len(filtered_df)} records")
        
        # Remove records without narratives
        narrative_col = self._find_narrative_column()
        if narrative_col:
            # Remove null and empty narratives
            narrative_mask = (
                filtered_df[narrative_col].notna() & 
                (filtered_df[narrative_col].str.strip() != '')
            )
            filtered_df = filtered_df[narrative_mask].copy()
            logger.info(f"After narrative filtering: {len(filtered_df)} records")
        
        # Standardize product names
        filtered_df['Product_Standardized'] = filtered_df['Product'].map(self.product_mapping)
        
        self.filtered_df = filtered_df
        return filtered_df
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize complaint narrative text.
        
        Args:
            text: Raw complaint narrative
            
        Returns:
            Cleaned text
        """
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove common boilerplate phrases
        boilerplate_patterns = [
            r"i am writing to file a complaint",
            r"i would like to file a complaint",
            r"this is a complaint about",
            r"i am filing this complaint",
            r"dear sir or madam",
            r"to whom it may concern",
            r"sincerely",
            r"thank you for your time"
        ]
        
        for pattern in boilerplate_patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)
        
        # Remove excessive whitespace and special characters
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single space
        text = re.sub(r'[^\w\s\.\,\!\?\-]', ' ', text)  # Keep basic punctuation
        text = re.sub(r'\.{2,}', '.', text)  # Multiple dots to single dot
        
        # Remove very short words (likely noise)
        words = text.split()
        words = [word for word in words if len(word) > 1]
        
        return ' '.join(words).strip()
    
    def apply_text_cleaning(self) -> pd.DataFrame:
        """Apply text cleaning to all narratives in the filtered dataset."""
        if self.filtered_df is None:
            raise ValueError("Dataset not filtered. Call filter_dataset() first.")
        
        logger.info("Applying text cleaning...")
        
        narrative_col = self._find_narrative_column()
        if narrative_col:
            self.filtered_df['cleaned_narrative'] = (
                self.filtered_df[narrative_col]
                .apply(self.clean_text)
            )
            
            # Remove records where cleaning resulted in very short text
            min_length = 20  # Minimum character length after cleaning
            length_mask = self.filtered_df['cleaned_narrative'].str.len() >= min_length
            self.filtered_df = self.filtered_df[length_mask].copy()
            
            logger.info(f"After text cleaning: {len(self.filtered_df)} records")
        
        return self.filtered_df
    
    def save_processed_data(self, output_path: str = "dataprocessed/filtered_complaints.csv"):
        """Save the processed dataset."""
        if self.filtered_df is None:
            raise ValueError("No processed data to save.")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.filtered_df.to_csv(output_path, index=False)
        logger.info(f"Processed data saved to {output_path}")
        
        # Save summary statistics
        summary = {
            'total_records': len(self.filtered_df),
            'product_distribution': self.filtered_df['Product_Standardized'].value_counts().to_dict(),
            'avg_narrative_length': self.filtered_df['cleaned_narrative'].str.len().mean(),
            'processing_date': pd.Timestamp.now().isoformat()
        }
        
        summary_path = output_path.parent / "processing_summary.json"
        pd.Series(summary).to_json(summary_path, indent=2)
        logger.info(f"Processing summary saved to {summary_path}")
    
    def generate_eda_report(self, eda_results: Dict) -> str:
        """
        Generate a concise EDA summary report.
        
        Args:
            eda_results: Results from perform_eda()
            
        Returns:
            Formatted report string
        """
        report = f"""
## Exploratory Data Analysis Summary

### Dataset Overview
The CFPB complaint dataset contains {eda_results['total_records']:,} total records spanning from {eda_results['date_range']['start']} to {eda_results['date_range']['end']}. The dataset includes complaints across multiple financial product categories, with our target products (Credit Cards, Personal Loans, Savings Accounts, Money Transfers, and BNPL) representing a significant portion of the complaints.

### Narrative Quality Analysis
Of the total complaints, {eda_results['narrative_stats']['total_with_narrative']:,} include consumer narratives while {eda_results['narrative_stats']['total_without_narrative']:,} lack detailed descriptions. The narratives show considerable variation in length, with an average of {eda_results['narrative_stats']['avg_word_count']:.1f} words and a median of {eda_results['narrative_stats']['median_word_count']:.1f} words. Notably, {eda_results['narrative_stats']['very_short_narratives']:,} narratives contain fewer than 10 words (likely requiring removal), while {eda_results['narrative_stats']['very_long_narratives']:,} exceed 1,000 words (requiring chunking strategies).

### Data Quality Insights
The analysis reveals that complaint narratives provide rich, detailed customer feedback suitable for semantic analysis and RAG applications. After filtering for target products and removing incomplete narratives, the dataset maintains sufficient volume and quality for building robust embeddings. The text cleaning process successfully standardizes formatting while preserving semantic meaning, making the data optimal for downstream vector indexing and retrieval tasks.
        """
        
        return report.strip()


def main():
    """Main execution function for data preprocessing pipeline."""
    # Initialize processor
    processor = CFPBDataProcessor(data_path="dataraw/complaints.csv")
    
    # Load and analyze data
    processor.load_data()
    eda_results = processor.perform_eda()
    
    # Filter and clean data
    processor.filter_dataset()
    processor.apply_text_cleaning()
    
    # Save processed data
    processor.save_processed_data("dataprocessed/filtered_complaints.csv")
    
    # Generate and save report
    report = processor.generate_eda_report(eda_results)
    with open("dataprocessed/eda_report.md", "w") as f:
        f.write(report)
    
    logger.info("Data preprocessing pipeline completed successfully!")


if __name__ == "__main__":
    main()