"""
Unit tests for data preprocessing module.
"""

import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_preprocessing import CFPBDataProcessor


class TestCFPBDataProcessor(unittest.TestCase):
    """Test cases for CFPBDataProcessor class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        # Create sample test data
        self.sample_data = pd.DataFrame({
            'Date received': ['2023-01-01', '2023-01-02', '2023-01-03', '2023-01-04', '2023-01-05'],
            'Product': [
                'Credit card or prepaid card',
                'Personal loan', 
                'Mortgage',  # Not in target products
                'Savings account',
                'Buy now pay later'
            ],
            'Consumer complaint narrative': [
                'I had issues with my credit card billing and unauthorized charges appeared.',
                'The personal loan application process was confusing and took too long.',
                None,  # Missing narrative
                'My savings account was charged unexpected fees without notification.',
                'The buy now pay later service did not work as advertised and caused problems.'
            ],
            'Company': ['Bank A', 'Bank B', 'Bank C', 'Bank D', 'Bank E'],
            'State': ['CA', 'NY', 'TX', 'FL', 'WA']
        })
        
        # Create temporary CSV file
        self.temp_dir = tempfile.mkdtemp()
        self.temp_csv_path = os.path.join(self.temp_dir, 'test_complaints.csv')
        self.sample_data.to_csv(self.temp_csv_path, index=False)
        
        # Initialize processor with test data
        self.processor = CFPBDataProcessor(data_path=self.temp_csv_path)
    
    def tearDown(self):
        """Clean up after each test method."""
        # Remove temporary files
        if os.path.exists(self.temp_csv_path):
            os.remove(self.temp_csv_path)
        os.rmdir(self.temp_dir)
    
    def test_init(self):
        """Test processor initialization."""
        processor = CFPBDataProcessor()
        self.assertEqual(str(processor.data_path), "data/raw/complaints.csv")
        self.assertIsNone(processor.df)
        self.assertIsNone(processor.filtered_df)
        self.assertIsInstance(processor.target_products, list)
        self.assertIsInstance(processor.product_mapping, dict)
    
    def test_load_data_success(self):
        """Test successful data loading."""
        df = self.processor.load_data()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 5)
        self.assertIsNotNone(self.processor.df)
        pd.testing.assert_frame_equal(df, self.sample_data)
    
    def test_load_data_file_not_found(self):
        """Test data loading with non-existent file."""
        processor = CFPBDataProcessor(data_path="nonexistent.csv")
        with self.assertRaises(FileNotFoundError):
            processor.load_data()
    
    def test_find_narrative_column(self):
        """Test narrative column detection."""
        self.processor.load_data()
        narrative_col = self.processor._find_narrative_column()
        self.assertEqual(narrative_col, 'Consumer complaint narrative')
    
    def test_find_narrative_column_not_found(self):
        """Test narrative column detection when column doesn't exist."""
        # Create data without narrative column
        data_no_narrative = self.sample_data.drop('Consumer complaint narrative', axis=1)
        temp_path = os.path.join(self.temp_dir, 'no_narrative.csv')
        data_no_narrative.to_csv(temp_path, index=False)
        
        processor = CFPBDataProcessor(data_path=temp_path)
        processor.load_data()
        narrative_col = processor._find_narrative_column()
        self.assertIsNone(narrative_col)
        
        os.remove(temp_path)
    
    def test_filter_dataset(self):
        """Test dataset filtering for target products and narratives."""
        self.processor.load_data()
        filtered_df = self.processor.filter_dataset()
        
        # Should have 3 records (excluding Mortgage and record with null narrative)
        self.assertEqual(len(filtered_df), 3)
        
        # Check that only target products remain
        products = filtered_df['Product'].unique()
        for product in products:
            self.assertIn(product, self.processor.target_products)
        
        # Check that Product_Standardized column was added
        self.assertIn('Product_Standardized', filtered_df.columns)
        
        # Check that no null narratives remain
        narrative_col = self.processor._find_narrative_column()
        self.assertTrue(filtered_df[narrative_col].notna().all())
    
    def test_clean_text_basic(self):
        """Test basic text cleaning functionality."""
        # Test normal text
        text = "I AM WRITING TO FILE A COMPLAINT about my credit card billing issues!!!"
        cleaned = self.processor.clean_text(text)
        expected = "about my credit card billing issues"
        self.assertEqual(cleaned, expected)
    
    def test_clean_text_edge_cases(self):
        """Test text cleaning with edge cases."""
        # Test None input
        self.assertEqual(self.processor.clean_text(None), "")
        
        # Test empty string
        self.assertEqual(self.processor.clean_text(""), "")
        
        # Test non-string input
        self.assertEqual(self.processor.clean_text(123), "")
        
        # Test text with excessive whitespace
        text = "This   has    too     many      spaces"
        cleaned = self.processor.clean_text(text)
        self.assertEqual(cleaned, "this has too many spaces")
        
        # Test text with special characters
        text = "Text with @#$%^&*() special characters!!!"
        cleaned = self.processor.clean_text(text)
        self.assertNotIn("@#$%^&*()", cleaned)
    
    def test_apply_text_cleaning(self):
        """Test applying text cleaning to the dataset."""
        self.processor.load_data()
        self.processor.filter_dataset()
        cleaned_df = self.processor.apply_text_cleaning()
        
        # Check that cleaned_narrative column was added
        self.assertIn('cleaned_narrative', cleaned_df.columns)
        
        # Check that all cleaned narratives have minimum length
        min_length = 20
        lengths = cleaned_df['cleaned_narrative'].str.len()
        self.assertTrue((lengths >= min_length).all())
    
    def test_perform_eda(self):
        """Test EDA functionality."""
        self.processor.load_data()
        eda_results = self.processor.perform_eda()
        
        # Check that EDA results contain expected keys
        expected_keys = ['total_records', 'total_columns', 'date_range', 'product_distribution']
        for key in expected_keys:
            self.assertIn(key, eda_results)
        
        # Check basic statistics
        self.assertEqual(eda_results['total_records'], 5)
        self.assertEqual(eda_results['total_columns'], 5)
        
        # Check product distribution
        self.assertIsInstance(eda_results['product_distribution'], dict)
    
    def test_generate_eda_report(self):
        """Test EDA report generation."""
        self.processor.load_data()
        eda_results = self.processor.perform_eda()
        report = self.processor.generate_eda_report(eda_results)
        
        self.assertIsInstance(report, str)
        self.assertIn("Exploratory Data Analysis Summary", report)
        self.assertIn("Dataset Overview", report)
        self.assertIn("Narrative Quality Analysis", report)
    
    def test_save_processed_data(self):
        """Test saving processed data."""
        self.processor.load_data()
        self.processor.filter_dataset()
        self.processor.apply_text_cleaning()
        
        # Save to temporary location
        output_path = os.path.join(self.temp_dir, 'processed_test.csv')
        self.processor.save_processed_data(output_path)
        
        # Check that file was created
        self.assertTrue(os.path.exists(output_path))
        
        # Check that summary file was created
        summary_path = os.path.join(self.temp_dir, 'processing_summary.json')
        self.assertTrue(os.path.exists(summary_path))
        
        # Clean up
        os.remove(output_path)
        os.remove(summary_path)
    
    def test_product_mapping(self):
        """Test product standardization mapping."""
        # Test that all target products have mappings
        for product in self.processor.target_products:
            self.assertIn(product, self.processor.product_mapping)
        
        # Test specific mappings
        self.assertEqual(self.processor.product_mapping['Credit card'], 'Credit Cards')
        self.assertEqual(self.processor.product_mapping['Personal loan'], 'Personal Loans')
    
    def test_integration_workflow(self):
        """Test complete data processing workflow."""
        # Run complete workflow
        self.processor.load_data()
        eda_results = self.processor.perform_eda()
        self.processor.filter_dataset()
        self.processor.apply_text_cleaning()
        
        # Verify final dataset
        final_df = self.processor.filtered_df
        self.assertIsNotNone(final_df)
        self.assertIn('cleaned_narrative', final_df.columns)
        self.assertIn('Product_Standardized', final_df.columns)
        
        # Verify data quality
        self.assertTrue(final_df['cleaned_narrative'].str.len().min() >= 20)
        self.assertTrue(final_df['Consumer complaint narrative'].notna().all())


if __name__ == '__main__':
    unittest.main()