"""
Image Preprocessing Module for YOLOv3 Object Detection
Provides various image enhancement and quality assessment functions
to improve detection accuracy for difficult images.
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional, List
import json


class ImagePreprocessor:
    """
    A comprehensive image preprocessing pipeline for object detection.
    
    Features:
    - CLAHE (Contrast Limited Adaptive Histogram Equalization)
    - Auto-brightness correction
    - Noise reduction (Gaussian, Bilateral, Median)
    - Image quality assessment (blur detection, brightness checking)
    - Smart resizing with aspect ratio preservation
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the preprocessor with configuration.
        
        Args:
            config: Dictionary containing preprocessing parameters.
                   If None, loads from config.json or uses defaults.
        """
        if config is None:
            try:
                with open('config.json', 'r') as f:
                    full_config = json.load(f)
                    config = full_config.get('preprocessing', {})
            except FileNotFoundError:
                config = {}
        
        self.config = self._get_default_config()
        self.config.update(config)
    
    def _get_default_config(self) -> Dict:
        """Return default configuration."""
        return {
            'clahe_enabled': True,
            'clahe_clip_limit': 2.0,
            'clahe_tile_grid_size': [8, 8],
            'noise_reduction_enabled': True,
            'noise_reduction_method': 'bilateral',
            'bilateral_d': 9,
            'bilateral_sigma_color': 75,
            'bilateral_sigma_space': 75,
            'gaussian_kernel_size': [5, 5],
            'median_kernel_size': 5,
            'auto_brightness_enabled': True,
            'quality_threshold': 30,
            'reject_poor_quality': False
        }
    
    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
        
        CLAHE enhances local contrast and is particularly effective for
        images with varying lighting conditions.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Enhanced image with improved contrast
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(
            clipLimit=self.config['clahe_clip_limit'],
            tileGridSize=tuple(self.config['clahe_tile_grid_size'])
        )
        l = clahe.apply(l)
        
        # Merge channels and convert back to BGR
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def adjust_brightness(self, image: np.ndarray) -> np.ndarray:
        """
        Automatically adjust brightness for under/overexposed images.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Brightness-corrected image
        """
        # Convert to HSV to work with brightness
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # Calculate mean brightness
        mean_brightness = np.mean(v)
        target_brightness = 127  # Mid-range brightness
        
        # Adjust if image is too dark or too bright
        if mean_brightness < 80 or mean_brightness > 175:
            # Calculate adjustment factor
            adjustment = target_brightness - mean_brightness
            
            # Apply adjustment to V channel
            v = cv2.add(v, int(adjustment * 0.5))
            
            # Merge back
            hsv = cv2.merge([h, s, v])
            adjusted = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            return adjusted
        
        return image
    
    def reduce_noise(self, image: np.ndarray, method: Optional[str] = None) -> np.ndarray:
        """
        Apply noise reduction filter to image.
        
        Args:
            image: Input image (BGR format)
            method: Noise reduction method ('bilateral', 'gaussian', 'median')
                   If None, uses config setting
            
        Returns:
            Denoised image
        """
        if method is None:
            method = self.config.get('noise_reduction_method', 'bilateral')
        
        if method == 'bilateral':
            # Bilateral filter preserves edges while reducing noise
            denoised = cv2.bilateralFilter(
                image,
                self.config['bilateral_d'],
                self.config['bilateral_sigma_color'],
                self.config['bilateral_sigma_space']
            )
        elif method == 'gaussian':
            # Gaussian blur for general noise reduction
            kernel_size = tuple(self.config['gaussian_kernel_size'])
            denoised = cv2.GaussianBlur(image, kernel_size, 0)
        elif method == 'median':
            # Median filter effective for salt-and-pepper noise
            kernel_size = self.config['median_kernel_size']
            denoised = cv2.medianBlur(image, kernel_size)
        else:
            denoised = image
        
        return denoised
    
    def assess_blur(self, image: np.ndarray) -> float:
        """
        Detect blur using Laplacian variance method.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Blur score (higher is sharper, lower is blurrier)
            Typically: >100 = sharp, 50-100 = acceptable, <50 = blurry
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        return float(laplacian_var)
    
    def assess_brightness(self, image: np.ndarray) -> Dict[str, float]:
        """
        Assess brightness levels of the image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with brightness metrics
        """
        # Convert to grayscale for overall brightness
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        
        # Categorize
        if mean_brightness < 60:
            category = 'dark'
        elif mean_brightness > 200:
            category = 'bright'
        else:
            category = 'normal'
        
        return {
            'mean': float(mean_brightness),
            'std': float(std_brightness),
            'category': category
        }
    
    def assess_quality(self, image: np.ndarray) -> Dict:
        """
        Comprehensive image quality assessment.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary containing quality metrics and overall score (0-100)
        """
        # Assess blur
        blur_score = self.assess_blur(image)
        
        # Assess brightness
        brightness_info = self.assess_brightness(image)
        
        # Calculate quality score (0-100)
        # Blur component (0-50 points)
        blur_points = min(50, blur_score / 2)
        
        # Brightness component (0-30 points)
        mean_brightness = brightness_info['mean']
        if 80 <= mean_brightness <= 175:
            brightness_points = 30
        elif 60 <= mean_brightness < 80 or 175 < mean_brightness <= 200:
            brightness_points = 20
        else:
            brightness_points = 10
        
        # Contrast component (0-20 points)
        std_brightness = brightness_info['std']
        contrast_points = min(20, std_brightness / 3)
        
        overall_score = blur_points + brightness_points + contrast_points
        
        # Determine if image is acceptable
        acceptable = overall_score >= self.config['quality_threshold']
        
        return {
            'overall_score': round(overall_score, 2),
            'blur_score': round(blur_score, 2),
            'brightness': brightness_info,
            'acceptable': acceptable,
            'threshold': self.config['quality_threshold']
        }
    
    def smart_resize(
        self,
        image: np.ndarray,
        target_size: Tuple[int, int],
        strategy: str = 'fit'
    ) -> np.ndarray:
        """
        Resize image intelligently with aspect ratio preservation.
        
        Args:
            image: Input image (BGR format)
            target_size: Target size as (width, height)
            strategy: Resize strategy:
                     'fit' - Fit inside target size with padding
                     'fill' - Fill target size (may crop)
                     'stretch' - Stretch to exact size (distorts)
            
        Returns:
            Resized image
        """
        height, width = image.shape[:2]
        target_width, target_height = target_size
        
        if strategy == 'stretch':
            # Simple resize without preserving aspect ratio
            return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
        
        # Calculate aspect ratios
        aspect_ratio = width / height
        target_aspect_ratio = target_width / target_height
        
        if strategy == 'fit':
            # Fit inside target size with padding
            if aspect_ratio > target_aspect_ratio:
                # Width is the limiting factor
                new_width = target_width
                new_height = int(target_width / aspect_ratio)
            else:
                # Height is the limiting factor
                new_height = target_height
                new_width = int(target_height * aspect_ratio)
            
            # Resize image
            resized = cv2.resize(
                image,
                (new_width, new_height),
                interpolation=cv2.INTER_LINEAR
            )
            
            # Create padded image
            padded = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            
            # Calculate padding offsets to center the image
            y_offset = (target_height - new_height) // 2
            x_offset = (target_width - new_width) // 2
            
            # Place resized image in center
            padded[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized
            
            return padded
        
        elif strategy == 'fill':
            # Fill target size, may crop
            if aspect_ratio > target_aspect_ratio:
                # Height is the limiting factor
                new_height = target_height
                new_width = int(target_height * aspect_ratio)
            else:
                # Width is the limiting factor
                new_width = target_width
                new_height = int(target_width / aspect_ratio)
            
            # Resize image
            resized = cv2.resize(
                image,
                (new_width, new_height),
                interpolation=cv2.INTER_LINEAR
            )
            
            # Crop to target size
            y_offset = (new_height - target_height) // 2
            x_offset = (new_width - target_width) // 2
            
            cropped = resized[
                y_offset:y_offset+target_height,
                x_offset:x_offset+target_width
            ]
            
            return cropped
        
        return image
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Apply full preprocessing pipeline to image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Tuple of (processed_image, quality_report)
        """
        # Assess initial quality
        initial_quality = self.assess_quality(image)
        
        # Check if image should be rejected
        if self.config.get('reject_poor_quality', False):
            if not initial_quality['acceptable']:
                return None, {
                    'rejected': True,
                    'reason': 'Poor quality image',
                    'initial_quality': initial_quality
                }
        
        processed = image.copy()
        steps_applied = []
        
        # Apply auto-brightness correction
        if self.config.get('auto_brightness_enabled', True):
            processed = self.adjust_brightness(processed)
            steps_applied.append('brightness_adjustment')
        
        # Apply CLAHE
        if self.config.get('clahe_enabled', True):
            processed = self.apply_clahe(processed)
            steps_applied.append('clahe')
        
        # Apply noise reduction
        if self.config.get('noise_reduction_enabled', True):
            processed = self.reduce_noise(processed)
            steps_applied.append('noise_reduction')
        
        # Assess final quality
        final_quality = self.assess_quality(processed)
        
        # Generate report
        report = {
            'rejected': False,
            'steps_applied': steps_applied,
            'initial_quality': initial_quality,
            'final_quality': final_quality,
            'improvement': round(
                final_quality['overall_score'] - initial_quality['overall_score'],
                2
            )
        }
        
        return processed, report


def main():
    """
    Standalone test/demo of preprocessing functionality.
    """
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python image_preprocessing.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"ERROR: Could not load image: {image_path}")
        sys.exit(1)
    
    # Create preprocessor
    preprocessor = ImagePreprocessor()
    
    # Preprocess image
    print("Processing image...")
    processed, report = preprocessor.preprocess(image)
    
    if report['rejected']:
        print(f"Image rejected: {report['reason']}")
        print(f"Quality score: {report['initial_quality']['overall_score']}")
        sys.exit(1)
    
    # Display report
    print("\n=== Preprocessing Report ===")
    print(f"Steps applied: {', '.join(report['steps_applied'])}")
    print(f"\nInitial Quality Score: {report['initial_quality']['overall_score']}/100")
    print(f"Final Quality Score: {report['final_quality']['overall_score']}/100")
    print(f"Improvement: {report['improvement']} points")
    print(f"\nBlur Score: {report['final_quality']['blur_score']:.2f}")
    print(f"Brightness: {report['final_quality']['brightness']['mean']:.1f} "
          f"({report['final_quality']['brightness']['category']})")
    
    # Show images
    cv2.imshow("Original", image)
    cv2.imshow("Processed", processed)
    
    # Save processed image
    output_path = image_path.rsplit('.', 1)[0] + '_preprocessed.jpg'
    cv2.imwrite(output_path, processed)
    print(f"\nProcessed image saved to: {output_path}")
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
