#!/usr/bin/env python3
"""
Test script to verify the new results directory structure works correctly.
"""

from pathlib import Path

def test_directory_structure():
    """Test that all expected directories can be created."""
    
    test_dirs = [
        "results/imputation/classification",
        "results/imputation/regression", 
        "results/post_prediction/mixed",
        "results/permutation_importance/classification",
        "results/logs"
    ]
    
    print("🧪 Testing new directory structure...")
    
    all_success = True
    for dir_path in test_dirs:
        path = Path(dir_path)
        try:
            path.mkdir(parents=True, exist_ok=True)
            if path.exists():
                print(f"✅ {dir_path}")
            else:
                print(f"❌ Failed to create {dir_path}")
                all_success = False
        except Exception as e:
            print(f"❌ Error creating {dir_path}: {e}")
            all_success = False
    
    if all_success:
        print("\n🎉 All directories created successfully!")
        print("📁 New structure is ready for use")
    else:
        print("\n❌ Some directories failed to create")
        return False
    
    return True

if __name__ == "__main__":
    test_directory_structure()
