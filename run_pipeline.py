"""
Complete RAG Data Preparation Pipeline
Executes the full pipeline from data download to vector store creation.
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_downloader import CFPBDataDownloader
from data_preprocessing import CFPBDataProcessor
from text_processing import ComplaintTextProcessor
from embedding_pipeline import EmbeddingPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def run_complete_pipeline():
    """Execute the complete RAG data preparation pipeline."""
    
    logger.info("=" * 60)
    logger.info("STARTING RAG DATA PREPARATION PIPELINE")
    logger.info("=" * 60)
    
    try:
        # Step 1: Download Data
        logger.info("\n" + "="*40)
        logger.info("STEP 1: DATA DOWNLOAD")
        logger.info("="*40)
        
        downloader = CFPBDataDownloader()
        raw_df = downloader.download_or_create_data(prefer_real=True, sample_size=5000)
        
        logger.info(f"✓ Downloaded {len(raw_df)} complaints")
        logger.info(f"✓ Product distribution: {raw_df['Product'].value_counts().to_dict()}")
        
        # Step 2: Data Preprocessing and EDA
        logger.info("\n" + "="*40)
        logger.info("STEP 2: DATA PREPROCESSING & EDA")
        logger.info("="*40)
        
        processor = CFPBDataProcessor(data_path="dataraw/complaints.csv")
        processor.load_data()
        
        # Perform EDA
        eda_results = processor.perform_eda()
        logger.info(f"✓ EDA completed - {eda_results['total_records']} total records")
        
        # Filter and clean data
        filtered_df = processor.filter_dataset()
        logger.info(f"✓ Filtered to {len(filtered_df)} target product complaints")
        
        cleaned_df = processor.apply_text_cleaning()
        logger.info(f"✓ Text cleaning completed - {len(cleaned_df)} clean records")
        
        # Save processed data
        processor.save_processed_data("dataprocessed/filtered_complaints.csv")
        
        # Generate EDA report
        eda_report = processor.generate_eda_report(eda_results)
        with open("dataprocessed/eda_report.md", "w") as f:
            f.write(eda_report)
        
        logger.info("✓ Processed data and EDA report saved")
        
        # Step 3: Text Processing and Chunking
        logger.info("\n" + "="*40)
        logger.info("STEP 3: TEXT PROCESSING & CHUNKING")
        logger.info("="*40)
        
        text_processor = ComplaintTextProcessor(
            chunk_size=512,
            chunk_overlap=50,
            sample_size=min(3000, len(cleaned_df))  # Adjust based on available data
        )
        
        sample_df, chunks = text_processor.process_complaints(cleaned_df)
        
        logger.info(f"✓ Created stratified sample of {len(sample_df)} complaints")
        logger.info(f"✓ Generated {len(chunks)} text chunks")
        
        # Save sample and chunks
        sample_df.to_csv("dataprocessed/stratified_sample.csv", index=False)
        
        import pandas as pd
        chunks_df = pd.DataFrame(chunks)
        chunks_df.to_csv("dataprocessed/text_chunks.csv", index=False)
        
        logger.info("✓ Sample and chunks saved")
        
        # Step 4: Embedding Generation and Vector Store
        logger.info("\n" + "="*40)
        logger.info("STEP 4: EMBEDDING & VECTOR STORE")
        logger.info("="*40)
        
        embedding_pipeline = EmbeddingPipeline(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            batch_size=32
        )
        
        # Benchmark performance
        sample_texts = chunks_df['text'].head(100).tolist()
        benchmark_results = embedding_pipeline.benchmark_pipeline(sample_texts)
        logger.info(f"✓ Benchmark: {benchmark_results['texts_per_second']:.2f} texts/second")
        
        # Create vector store
        vector_store = embedding_pipeline.create_vector_store(chunks_df)
        logger.info(f"✓ Vector store created with {vector_store.index.ntotal} embeddings")
        
        # Save pipeline
        embedding_pipeline.save_pipeline("vector_store")
        
        # Save benchmark results
        import json
        with open("dataprocessed/embedding_benchmark.json", 'w') as f:
            json.dump(benchmark_results, f, indent=2)
        
        logger.info("✓ Vector store and benchmark results saved")
        
        # Step 5: Test Search Functionality
        logger.info("\n" + "="*40)
        logger.info("STEP 5: TESTING SEARCH FUNCTIONALITY")
        logger.info("="*40)
        
        test_queries = [
            "credit card billing error",
            "unauthorized charges on my account", 
            "personal loan application issues",
            "savings account fees",
            "money transfer problems"
        ]
        
        for query in test_queries:
            query_embedding = embedding_pipeline.embedding_generator.generate_embeddings([query])
            similarities, results = vector_store.search(query_embedding[0], k=3)
            
            logger.info(f"\nQuery: '{query}'")
            for i, (sim, result) in enumerate(zip(similarities, results)):
                product = result.get('product', 'N/A')
                logger.info(f"  {i+1}. Similarity: {sim:.3f}, Product: {product}")
        
        # Final Summary
        logger.info("\n" + "="*60)
        logger.info("PIPELINE COMPLETION SUMMARY")
        logger.info("="*60)
        
        summary = {
            'total_raw_complaints': len(raw_df),
            'filtered_complaints': len(cleaned_df),
            'stratified_sample_size': len(sample_df),
            'total_chunks': len(chunks),
            'vector_store_size': vector_store.index.ntotal,
            'embedding_dimension': embedding_pipeline.embedding_generator.embedding_dim,
            'processing_speed': f"{benchmark_results['texts_per_second']:.2f} texts/second"
        }
        
        logger.info("Pipeline Results:")
        for key, value in summary.items():
            logger.info(f"  {key}: {value}")
        
        # Save final summary
        with open("dataprocessed/pipeline_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info("\n✅ RAG DATA PREPARATION PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("✅ All components ready for RAG chatbot implementation")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Pipeline failed: {str(e)}")
        logger.exception("Full error traceback:")
        return False


if __name__ == "__main__":
    success = run_complete_pipeline()
    sys.exit(0 if success else 1)