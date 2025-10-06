#!/usr/bin/env python3
"""
Setup verification script for the restructured RF-Imputation package.

This script verifies that the new package structure is working correctly.
"""

import os
import sys
from pathlib import Path


def check_package_structure():
    """Check if the new package structure exists."""
    print("🔍 Checking package structure...")
    
    required_dirs = [
        "rfimputation/",
        "rfimputation/core/", 
        "rfimputation/methods/",
        "rfimputation/utils/",
        "rfimputation/datasets/",
        "tests/",
        "tests/test_core/",
        "tests/test_methods/", 
        "tests/test_utils/",
        "tests/test_integration/",
        "docs/",
        "examples/",
        "experiments/",
        "scripts/",
        ".github/workflows/"
    ]
    
    all_good = True
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"  ✅ {dir_path}")
        else:
            print(f"  ❌ {dir_path} (missing)")
            all_good = False
    
    return all_good


def check_essential_files():
    """Check if essential configuration files exist."""
    print("\n📄 Checking essential files...")
    
    required_files = [
        "pyproject.toml",
        "setup.py", 
        "LICENSE",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        ".gitignore",
        ".github/workflows/ci.yml",
        "rfimputation/__init__.py",
        "tests/conftest.py"
    ]
    
    all_good = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path} (missing)")
            all_good = False
    
    return all_good


def check_package_import():
    """Test if the package can be imported."""
    print("\n📦 Testing package import...")
    
    try:
        import rfimputation
        print(f"  ✅ Package imported successfully")
        print(f"  📋 Version: {rfimputation.__version__}")
        print(f"  👥 Author: {rfimputation.__author__}")
        return True
    except Exception as e:
        print(f"  ❌ Import failed: {e}")
        return False


def check_tests():
    """Check if tests can run."""
    print("\n🧪 Checking test suite...")
    
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-v"],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            print("  ✅ All tests passed")
            return True
        else:
            print(f"  ❌ Tests failed with return code {result.returncode}")
            print(f"  📝 Output: {result.stdout[-200:]}")  # Last 200 chars
            return False
    except Exception as e:
        print(f"  ❌ Test execution failed: {e}")
        return False


def check_development_setup():
    """Check development environment setup."""
    print("\n🛠️ Checking development setup...")
    
    # Check if virtual environment is active
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("  ✅ Virtual environment active")
        venv_good = True
    else:
        print("  ⚠️ Virtual environment not detected (recommended for development)")
        venv_good = False
    
    # Check required packages
    required_packages = ['numpy', 'pandas', 'scikit-learn', 'pytest']
    packages_good = True
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package} installed")
        except ImportError:
            print(f"  ❌ {package} not installed")
            packages_good = False
    
    return venv_good and packages_good


def print_next_steps():
    """Print recommended next steps."""
    print("\n🚀 Next Steps:")
    print("=" * 50)
    print("1. 🔧 Fix import issues in core modules:")
    print("   - Update sklearn compatibility in rfgap.py")
    print("   - Fix relative imports in methods/")
    print("   - Update import paths throughout codebase")
    print()
    print("2. ✅ Enhance test suite:")
    print("   - Add real tests for core functionality")
    print("   - Add integration tests")
    print("   - Set up test data fixtures")
    print()
    print("3. 📚 Complete documentation:")
    print("   - Add API documentation with Sphinx")
    print("   - Create tutorial notebooks")
    print("   - Add usage examples")
    print()
    print("4. 🎨 Code quality improvements:")
    print("   - Run black for code formatting")
    print("   - Add type hints throughout")
    print("   - Set up pre-commit hooks")
    print()
    print("5. 🚢 Deployment preparation:")
    print("   - Test package installation")
    print("   - Set up automated releases")
    print("   - Add PyPI publishing workflow")


def main():
    """Main verification function."""
    print("🔬 RF-Imputation: Package Restructuring Verification")
    print("=" * 60)
    
    # Run all checks
    structure_ok = check_package_structure()
    files_ok = check_essential_files()
    import_ok = check_package_import()
    tests_ok = check_tests()
    dev_ok = check_development_setup()
    
    # Summary
    print("\n📊 Summary:")
    print("-" * 20)
    
    checks = [
        ("Package Structure", structure_ok),
        ("Essential Files", files_ok),
        ("Package Import", import_ok),
        ("Test Suite", tests_ok), 
        ("Development Setup", dev_ok)
    ]
    
    passed = sum(1 for _, ok in checks if ok)
    total = len(checks)
    
    for name, ok in checks:
        status = "✅" if ok else "❌"
        print(f"{status} {name}")
    
    print(f"\n🎯 Overall: {passed}/{total} checks passed")
    
    if passed == total:
        print("🎉 Restructuring completed successfully!")
        print("💡 The package is ready for further development.")
    else:
        print("🚧 Some issues need to be addressed.")
        print("📋 See the checklist above for next steps.")
    
    print_next_steps()


if __name__ == "__main__":
    main()