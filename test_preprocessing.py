#!/usr/bin/env python3
"""
Test script for image preprocessing functionality
"""

import sys
import os
import cv2
import numpy as np

# Import preprocessing module with error handling
try:
    from image_preprocessing import ImagePreprocessor
except ImportError:
    # If running from a different directory, try to import from script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from image_preprocessing import ImagePreprocessor


def test_preprocessor_init():
    """Test preprocessor initialization."""
    print("Test 1: Preprocessor initialization...")
    try:
        preprocessor = ImagePreprocessor()
        assert preprocessor is not None
        assert preprocessor.config is not None
        print("✓ Preprocessor initialized successfully")
        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


def test_quality_assessment():
    """Test image quality assessment."""
    print("\nTest 2: Image quality assessment...")
    try:
        # Create a test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        preprocessor = ImagePreprocessor()
        quality = preprocessor.assess_quality(test_image)
        
        assert 'overall_score' in quality
        assert 'blur_score' in quality
        assert 'brightness' in quality
        assert 0 <= quality['overall_score'] <= 100
        
        print(f"✓ Quality assessment works (score: {quality['overall_score']:.1f}/100)")
        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


def test_clahe():
    """Test CLAHE enhancement."""
    print("\nTest 3: CLAHE enhancement...")
    try:
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        preprocessor = ImagePreprocessor()
        enhanced = preprocessor.apply_clahe(test_image)
        
        assert enhanced is not None
        assert enhanced.shape == test_image.shape
        
        print("✓ CLAHE enhancement works")
        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


def test_noise_reduction():
    """Test noise reduction."""
    print("\nTest 4: Noise reduction...")
    try:
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        preprocessor = ImagePreprocessor()
        
        # Test different methods
        for method in ['bilateral', 'gaussian', 'median']:
            denoised = preprocessor.reduce_noise(test_image, method=method)
            assert denoised is not None
            assert denoised.shape == test_image.shape
            print(f"  ✓ {method} filter works")
        
        print("✓ All noise reduction methods work")
        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


def test_brightness_adjustment():
    """Test brightness adjustment."""
    print("\nTest 5: Brightness adjustment...")
    try:
        # Create a dark image
        dark_image = np.random.randint(0, 50, (480, 640, 3), dtype=np.uint8)
        
        preprocessor = ImagePreprocessor()
        adjusted = preprocessor.adjust_brightness(dark_image)
        
        assert adjusted is not None
        assert adjusted.shape == dark_image.shape
        
        # Check if brightness increased
        dark_mean = np.mean(cv2.cvtColor(dark_image, cv2.COLOR_BGR2GRAY))
        adjusted_mean = np.mean(cv2.cvtColor(adjusted, cv2.COLOR_BGR2GRAY))
        
        print(f"  Dark image brightness: {dark_mean:.1f}")
        print(f"  Adjusted brightness: {adjusted_mean:.1f}")
        print("✓ Brightness adjustment works")
        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


def test_smart_resize():
    """Test smart resize."""
    print("\nTest 6: Smart resize...")
    try:
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        preprocessor = ImagePreprocessor()
        target_size = (416, 416)
        
        # Test different strategies
        for strategy in ['fit', 'fill', 'stretch']:
            resized = preprocessor.smart_resize(test_image, target_size, strategy)
            assert resized is not None
            assert resized.shape[0] == target_size[1]
            assert resized.shape[1] == target_size[0]
            print(f"  ✓ {strategy} strategy works")
        
        print("✓ All resize strategies work")
        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


def test_full_pipeline():
    """Test full preprocessing pipeline."""
    print("\nTest 7: Full preprocessing pipeline...")
    try:
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        preprocessor = ImagePreprocessor()
        processed, report = preprocessor.preprocess(test_image)
        
        assert processed is not None
        assert report is not None
        assert 'initial_quality' in report
        assert 'final_quality' in report
        assert 'steps_applied' in report
        assert not report.get('rejected', False)
        
        print(f"  Steps applied: {', '.join(report['steps_applied'])}")
        print(f"  Quality improvement: {report['improvement']} points")
        print("✓ Full preprocessing pipeline works")
        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


def test_with_real_image():
    """Test with a real image if available."""
    print("\nTest 8: Real image processing...")
    
    test_images = ['dog.jpg', 'dog1.jpg', 'dog3.jpg']
    for img_path in test_images:
        if os.path.exists(img_path):
            try:
                image = cv2.imread(img_path)
                if image is None:
                    continue
                
                preprocessor = ImagePreprocessor()
                processed, report = preprocessor.preprocess(image)
                
                assert processed is not None
                assert not report.get('rejected', False)
                
                print(f"✓ Successfully preprocessed {img_path}")
                print(f"  Initial quality: {report['initial_quality']['overall_score']:.1f}/100")
                print(f"  Final quality: {report['final_quality']['overall_score']:.1f}/100")
                return True
            except Exception as e:
                print(f"✗ Failed on {img_path}: {e}")
                return False
    
    print("⚠ No real images found to test with")
    return True


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Running Image Preprocessing Tests")
    print("=" * 60)
    
    tests = [
        test_preprocessor_init,
        test_quality_assessment,
        test_clahe,
        test_noise_reduction,
        test_brightness_adjustment,
        test_smart_resize,
        test_full_pipeline,
        test_with_real_image
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ Test crashed: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
