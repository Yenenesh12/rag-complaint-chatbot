#!/usr/bin/env python3
"""
Quick test script for the retriever
"""

import sys
import os
sys.path.append('src')

try:
    from retriever import ProfessionalRetriever
    print("✓ Successfully imported ProfessionalRetriever")
    
    # Try to initialize
    print("Initializing retriever...")
    retriever = ProfessionalRetriever()
    print("✓ Retriever initialized successfully")
    
    # Validate setup
    validation = retriever.validate_setup()
    print("\nComponent Validation:")
    for component, status in validation.items():
        status_icon = "✓" if status else "✗"
        print(f"  {status_icon} {component}: {status}")
    
    if validation["all_components_valid"]:
        print("\n✅ All components are valid!")
        
        # Test a simple query
        print("\nTesting simple query...")
        results = retriever.retrieve("credit card billing issues", k=2)
        print(f"Found {len(results)} results")
        
        if results:
            for i, result in enumerate(results, 1):
                print(f"  {i}. Score: {result.similarity_score:.3f}")
                print(f"     Text: {result.text[:100]}...")
    else:
        print("\n⚠️ Some components failed validation")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()