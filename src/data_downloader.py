"""
CFPB Data Downloader
Downloads and prepares the Consumer Complaint Database from CFPB.
"""

import pandas as pd
import requests
from pathlib import Path
import logging
from typing import Optional
import zipfile
import io

logger = logging.getLogger(__name__)

class CFPBDataDownloader:
    """
    Download and prepare CFPB Consumer Complaint Database.
    """
    
    def __init__(self, data_dir: str = "dataraw"):
        """
        Initialize the data downloader.
        
        Args:
            data_dir: Directory to save raw data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # CFPB API endpoint for complaint data
        self.api_url = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
        self.csv_url = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
        
    def download_sample_data(self, sample_size: int = 50000) -> pd.DataFrame:
        """
        Download a sample of CFPB complaint data via API.
        
        Args:
            sample_size: Number of records to download
            
        Returns:
            DataFrame with complaint data
        """
        logger.info(f"Downloading sample of {sample_size} CFPB complaints...")
        
        # API parameters for targeted products
        target_products = [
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
        
        all_data = []
        records_per_request = 1000  # API limit
        
        for product in target_products:
            logger.info(f"Downloading complaints for: {product}")
            
            offset = 0
            product_records = 0
            target_per_product = sample_size // len(target_products)
            
            while product_records < target_per_product:
                params = {
                    'product': product,
                    'size': min(records_per_request, target_per_product - product_records),
                    'offset': offset,
                    'format': 'json',
                    'field': ['complaint_id', 'date_received', 'product', 'sub_product', 
                             'issue', 'sub_issue', 'consumer_complaint_narrative', 
                             'company', 'state', 'zip_code', 'consumer_consent_provided']
                }
                
                try:
                    response = requests.get(self.api_url, params=params, timeout=30)
                    response.raise_for_status()
                    
                    data = response.json()
                    hits = data.get('hits', [])
                    
                    if not hits:
                        break
                    
                    # Convert to DataFrame
                    df_batch = pd.DataFrame(hits)
                    
                    # Filter for records with narratives
                    df_batch = df_batch[df_batch['consumer_complaint_narrative'].notna()]
                    df_batch = df_batch[df_batch['consumer_complaint_narrative'].str.strip() != '']
                    
                    all_data.append(df_batch)
                    product_records += len(df_batch)
                    offset += records_per_request
                    
                    logger.info(f"  Downloaded {product_records} records for {product}")
                    
                except requests.RequestException as e:
                    logger.error(f"Error downloading data for {product}: {e}")
                    break
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            
            # Standardize column names
            column_mapping = {
                'complaint_id': 'Complaint ID',
                'date_received': 'Date received', 
                'product': 'Product',
                'sub_product': 'Sub-product',
                'issue': 'Issue',
                'sub_issue': 'Sub-issue',
                'consumer_complaint_narrative': 'Consumer complaint narrative',
                'company': 'Company',
                'state': 'State',
                'zip_code': 'ZIP code',
                'consumer_consent_provided': 'Consumer consent provided'
            }
            
            combined_df = combined_df.rename(columns=column_mapping)
            
            # Save raw data
            output_path = self.data_dir / "complaints.csv"
            combined_df.to_csv(output_path, index=False)
            
            logger.info(f"Downloaded {len(combined_df)} total complaints")
            logger.info(f"Data saved to {output_path}")
            
            return combined_df
        
        else:
            raise ValueError("No data downloaded successfully")
    
    def create_synthetic_sample(self, size: int = 1000) -> pd.DataFrame:
        """
        Create synthetic sample data for testing when API is unavailable.
        
        Args:
            size: Number of synthetic records to create
            
        Returns:
            DataFrame with synthetic complaint data
        """
        logger.info(f"Creating synthetic sample data with {size} records...")
        
        import random
        from datetime import datetime, timedelta
        
        # Sample data templates
        products = [
            "Credit card or prepaid card",
            "Personal loan", 
            "Savings account",
            "Money transfer, virtual currency, or money service",
            "Buy now pay later"
        ]
        
        companies = [
            "BANK OF AMERICA", "WELLS FARGO", "CHASE", "CITIBANK", 
            "CAPITAL ONE", "DISCOVER", "AMERICAN EXPRESS", "SYNCHRONY"
        ]
        
        states = ["CA", "NY", "TX", "FL", "IL", "PA", "OH", "GA", "NC", "MI"]
        
        issues = [
            "Billing disputes", "Unauthorized charges", "Payment processing",
            "Account management", "Customer service", "Interest rates",
            "Fees", "Credit reporting", "Fraud protection", "Account closure"
        ]
        
        narrative_templates = [
            "I noticed unauthorized charges on my {product} account totaling ${amount}. When I contacted {company}, they were unhelpful and refused to investigate properly.",
            "My {product} was charged unexpected fees of ${amount} without proper notification. This has caused significant financial hardship.",
            "I applied for a {product} and the process was confusing. The company provided misleading information about terms and conditions.",
            "There are billing errors on my {product} statement. I have been trying to resolve this for months but {company} keeps giving me the runaround.",
            "The customer service for my {product} is terrible. I have been on hold for hours trying to resolve a simple issue with my account.",
            "I was promised certain terms for my {product} but the actual terms are completely different. This feels like deceptive practices.",
            "My {product} account was closed without proper notice. This has damaged my credit score and caused financial problems.",
            "The interest rate on my {product} was increased without proper notification. This violates the original agreement I signed.",
            "I have been trying to make payments on my {product} but the company's system keeps rejecting valid payments.",
            "The company reported incorrect information about my {product} to credit bureaus. This has negatively impacted my credit score."
        ]
        
        synthetic_data = []
        
        for i in range(size):
            product = random.choice(products)
            company = random.choice(companies)
            amount = random.randint(50, 5000)
            
            # Generate narrative
            template = random.choice(narrative_templates)
            narrative = template.format(
                product=product.lower(),
                company=company,
                amount=amount
            )
            
            # Add some variation to narratives
            if random.random() < 0.3:
                narrative += f" I have been a customer for {random.randint(1, 15)} years and this treatment is unacceptable."
            
            if random.random() < 0.2:
                narrative += " I am considering legal action if this is not resolved promptly."
            
            # Generate date within last 3 years
            start_date = datetime.now() - timedelta(days=1095)
            random_days = random.randint(0, 1095)
            date_received = start_date + timedelta(days=random_days)
            
            record = {
                'Complaint ID': f"SYNTH{i+1:06d}",
                'Date received': date_received.strftime('%Y-%m-%d'),
                'Product': product,
                'Sub-product': None,
                'Issue': random.choice(issues),
                'Sub-issue': None,
                'Consumer complaint narrative': narrative,
                'Company': company,
                'State': random.choice(states),
                'ZIP code': f"{random.randint(10000, 99999)}",
                'Consumer consent provided': random.choice(['Yes', 'No', None])
            }
            
            synthetic_data.append(record)
        
        df = pd.DataFrame(synthetic_data)
        
        # Save synthetic data
        output_path = self.data_dir / "complaints.csv"
        df.to_csv(output_path, index=False)
        
        logger.info(f"Created {len(df)} synthetic complaints")
        logger.info(f"Data saved to {output_path}")
        
        return df
    
    def download_or_create_data(self, prefer_real: bool = True, sample_size: int = 10000) -> pd.DataFrame:
        """
        Download real data if possible, otherwise create synthetic data.
        
        Args:
            prefer_real: Whether to try real data first
            sample_size: Size of dataset to create
            
        Returns:
            DataFrame with complaint data
        """
        if prefer_real:
            try:
                return self.download_sample_data(sample_size)
            except Exception as e:
                logger.warning(f"Failed to download real data: {e}")
                logger.info("Falling back to synthetic data...")
                return self.create_synthetic_sample(sample_size)
        else:
            return self.create_synthetic_sample(sample_size)


def main():
    """Main execution for data download."""
    downloader = CFPBDataDownloader()
    
    # Try to download real data, fall back to synthetic
    df = downloader.download_or_create_data(prefer_real=True, sample_size=5000)
    
    logger.info("Data download completed successfully!")
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Products: {df['Product'].value_counts().to_dict()}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()