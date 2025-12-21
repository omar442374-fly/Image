#!/usr/bin/env python3
"""
Example usage of image preprocessing and YOLOv3 integration
Demonstrates various features of the enhanced system.
"""

import cv2
import sys
from image_preprocessing import ImagePreprocessor


def example_1_basic_preprocessing():
    """Example 1: Basic image preprocessing"""
    print("\n" + "="*60)
    print("Example 1: Basic Image Preprocessing")
    print("="*60)
    
    # Load image
    image = cv2.imread('dog.jpg')
    if image is None:
        print("Error: Could not load dog.jpg")
        return
    
    # Create preprocessor with default settings
    preprocessor = ImagePreprocessor()
    
    # Assess initial quality
    initial_quality = preprocessor.assess_quality(image)
    print(f"\nInitial Image Quality:")
    print(f"  Overall Score: {initial_quality['overall_score']:.1f}/100")
    print(f"  Blur Score: {initial_quality['blur_score']:.2f}")
    print(f"  Brightness: {initial_quality['brightness']['mean']:.1f}")
    print(f"  Category: {initial_quality['brightness']['category']}")
    
    # Apply preprocessing
    processed, report = preprocessor.preprocess(image)
    
    print(f"\nPreprocessing Results:")
    print(f"  Steps Applied: {', '.join(report['steps_applied'])}")
    print(f"  Final Quality Score: {report['final_quality']['overall_score']:.1f}/100")
    print(f"  Improvement: +{report['improvement']} points")


def example_2_custom_config():
    """Example 2: Custom preprocessing configuration"""
    print("\n" + "="*60)
    print("Example 2: Custom Preprocessing Configuration")
    print("="*60)
    
    # Custom configuration
    custom_config = {
        'clahe_enabled': True,
        'clahe_clip_limit': 3.0,
        'noise_reduction_enabled': True,
        'noise_reduction_method': 'bilateral',
        'auto_brightness_enabled': False,
        'quality_threshold': 50
    }
    
    # Create preprocessor with custom config
    preprocessor = ImagePreprocessor(custom_config)
    
    # Load image
    image = cv2.imread('dog.jpg')
    if image is None:
        print("Error: Could not load dog.jpg")
        return
    
    # Apply preprocessing
    processed, report = preprocessor.preprocess(image)
    
    print(f"\nCustom Configuration Results:")
    print(f"  CLAHE Clip Limit: {preprocessor.config['clahe_clip_limit']}")
    print(f"  Noise Reduction: {preprocessor.config['noise_reduction_method']}")
    print(f"  Auto Brightness: {preprocessor.config['auto_brightness_enabled']}")
    print(f"  Quality Threshold: {preprocessor.config['quality_threshold']}")
    print(f"\n  Final Quality: {report['final_quality']['overall_score']:.1f}/100")


def example_3_individual_operations():
    """Example 3: Using individual preprocessing operations"""
    print("\n" + "="*60)
    print("Example 3: Individual Preprocessing Operations")
    print("="*60)
    
    image = cv2.imread('dog.jpg')
    if image is None:
        print("Error: Could not load dog.jpg")
        return
    
    preprocessor = ImagePreprocessor()
    
    # Apply CLAHE only
    clahe_image = preprocessor.apply_clahe(image)
    print("\n✓ Applied CLAHE enhancement")
    
    # Apply brightness adjustment only
    bright_image = preprocessor.adjust_brightness(image)
    print("✓ Applied brightness adjustment")
    
    # Apply noise reduction only
    denoised_image = preprocessor.reduce_noise(image, method='bilateral')
    print("✓ Applied bilateral noise reduction")
    
    # Smart resize
    resized_image = preprocessor.smart_resize(image, (416, 416), strategy='fit')
    print("✓ Applied smart resize (fit strategy)")
    print(f"  Original size: {image.shape[1]}x{image.shape[0]}")
    print(f"  Resized to: {resized_image.shape[1]}x{resized_image.shape[0]}")


def example_4_quality_assessment():
    """Example 4: Detailed quality assessment"""
    print("\n" + "="*60)
    print("Example 4: Detailed Quality Assessment")
    print("="*60)
    
    image = cv2.imread('dog.jpg')
    if image is None:
        print("Error: Could not load dog.jpg")
        return
    
    preprocessor = ImagePreprocessor()
    
    # Assess blur
    blur_score = preprocessor.assess_blur(image)
    print(f"\nBlur Assessment:")
    print(f"  Blur Score: {blur_score:.2f}")
    if blur_score > 100:
        print("  Assessment: Sharp image")
    elif blur_score > 50:
        print("  Assessment: Acceptable sharpness")
    else:
        print("  Assessment: Blurry image")
    
    # Assess brightness
    brightness_info = preprocessor.assess_brightness(image)
    print(f"\nBrightness Assessment:")
    print(f"  Mean Brightness: {brightness_info['mean']:.1f}")
    print(f"  Std Deviation: {brightness_info['std']:.1f}")
    print(f"  Category: {brightness_info['category']}")
    
    # Full quality assessment
    quality = preprocessor.assess_quality(image)
    print(f"\nOverall Quality Assessment:")
    print(f"  Overall Score: {quality['overall_score']:.1f}/100")
    print(f"  Acceptable: {quality['acceptable']}")
    print(f"  Threshold: {quality['threshold']}")


def example_5_resize_strategies():
    """Example 5: Different resize strategies"""
    print("\n" + "="*60)
    print("Example 5: Smart Resize Strategies")
    print("="*60)
    
    image = cv2.imread('dog.jpg')
    if image is None:
        print("Error: Could not load dog.jpg")
        return
    
    preprocessor = ImagePreprocessor()
    target_size = (416, 416)
    
    print(f"\nOriginal image size: {image.shape[1]}x{image.shape[0]}")
    print(f"Target size: {target_size[0]}x{target_size[1]}")
    
    # Fit strategy
    fit_image = preprocessor.smart_resize(image, target_size, strategy='fit')
    print(f"\nFit strategy (preserves aspect ratio with padding):")
    print(f"  Result size: {fit_image.shape[1]}x{fit_image.shape[0]}")
    
    # Fill strategy
    fill_image = preprocessor.smart_resize(image, target_size, strategy='fill')
    print(f"\nFill strategy (fills target, may crop):")
    print(f"  Result size: {fill_image.shape[1]}x{fill_image.shape[0]}")
    
    # Stretch strategy
    stretch_image = preprocessor.smart_resize(image, target_size, strategy='stretch')
    print(f"\nStretch strategy (exact size, may distort):")
    print(f"  Result size: {stretch_image.shape[1]}x{stretch_image.shape[0]}")


def main():
    """Run all examples"""
    print("\n" + "="*60)
    print("Image Preprocessing Examples")
    print("="*60)
    
    examples = [
        example_1_basic_preprocessing,
        example_2_custom_config,
        example_3_individual_operations,
        example_4_quality_assessment,
        example_5_resize_strategies
    ]
    
    for example in examples:
        try:
            example()
        except Exception as e:
            print(f"\nError in example: {e}")
    
    print("\n" + "="*60)
    print("Examples completed!")
    print("="*60)


if __name__ == '__main__':
    main()
