# Object detection using deep learning with OpenCV and Python 

OpenCV `dnn` module supports running inference on pre-trained deep learning models from popular frameworks like Caffe, Torch and TensorFlow. 

When it comes to object detection, popular detection frameworks are
 * YOLO
 * SSD
 * Faster R-CNN
 
 Support for running YOLO/DarkNet has been added to OpenCV dnn module recently. 
 
 ## Dependencies
  * opencv-python
  * numpy
  * Pillow (for GUI)
  
`pip install -r requirements.txt`

Or install individually:

`pip install numpy opencv-python Pillow`

**Note: Compatibility with Python 2.x is not officially tested.**

 ## YOLO (You Only Look Once)
 
 Download the pre-trained YOLO v3 weights file from this [link](https://pjreddie.com/media/files/yolov3.weights) and place it in the current directory or you can directly download to the current directory in terminal using
 
 `$ wget https://pjreddie.com/media/files/yolov3.weights`

## Features

### 1. Image Preprocessing Pipeline

The project now includes advanced image preprocessing capabilities to improve detection accuracy:

- **CLAHE (Contrast Limited Adaptive Histogram Equalization)** - Enhances local contrast
- **Auto-brightness correction** - Adjusts underexposed/overexposed images
- **Noise reduction** - Three methods: Bilateral, Gaussian, and Median filtering
- **Image quality assessment** - Automatic blur detection and quality scoring
- **Smart resizing** - Aspect ratio preservation with padding

#### Using Preprocessing in CLI

```bash
# Basic detection with preprocessing
python yolo_opencv.py --image dog.jpg --config yolov3.cfg --weights yolov3.weights --classes yolov3.txt --preprocess

# Show quality metrics
python yolo_opencv.py --image dog.jpg --config yolov3.cfg --weights yolov3.weights --classes yolov3.txt --preprocess --show-quality
```

#### Standalone Preprocessing

```bash
# Test preprocessing on an image
python image_preprocessing.py dog.jpg
```

### 2. Interactive GUI

A user-friendly graphical interface for non-technical users:

```bash
python yolo_gui.py
```

#### GUI Features:
- **Real-time parameter adjustment** - Sliders for confidence and NMS thresholds
- **Side-by-side preview** - Compare original and processed images
- **Preprocessing controls** - Enable/disable individual preprocessing steps
- **Batch processing** - Process multiple images from a folder
- **Configuration management** - Save and load settings as presets
- **Detection summary** - View object counts and quality metrics

#### GUI Workflow:
1. Click "Load Model" and select your YOLO config, weights, and classes files
2. Click "Browse Image" to load an image
3. Adjust settings using sliders and checkboxes
4. Click "Process Image" to run detection
5. View results in the bottom panel
6. Save configuration for future use

## Basic Usage (Command Line)
 
Provided all the files are in the current directory, below command will apply object detection on the input image `dog.jpg`.
 
```bash
python yolo_opencv.py --image dog.jpg --config yolov3.cfg --weights yolov3.weights --classes yolov3.txt
```

**Command format** 

```bash
python yolo_opencv.py --image /path/to/input/image --config /path/to/config/file --weights /path/to/weights/file --classes /path/to/classes/file
```

## Configuration

The `config.json` file contains all default settings:

```json
{
  "detection": {
    "confidence_threshold": 0.5,
    "nms_threshold": 0.4
  },
  "preprocessing": {
    "enabled": false,
    "clahe_enabled": true,
    "noise_reduction_enabled": true,
    "auto_brightness_enabled": true,
    "quality_threshold": 30
  }
}
```

Modify this file to change default behavior or save custom presets from the GUI.

## Preprocessing Examples

### Before and After Preprocessing

**Low-light Image:**
- Before: Dark image with poor contrast
- After: Enhanced brightness and contrast, better detection accuracy

**Noisy Image:**
- Before: Grainy image with artifacts
- After: Smooth image with preserved edges

**Blurry Image:**
- Before: Out of focus, quality score: 35/100
- After: Cannot fix blur, but quality assessment warns user

## Sample Output

![Sample Detection](object-detection.jpg)

## Advanced Usage

### Custom Preprocessing Configuration

Create a custom configuration file:

```json
{
  "preprocessing": {
    "clahe_clip_limit": 3.0,
    "bilateral_d": 9,
    "quality_threshold": 40
  }
}
```

### Batch Processing

Use the GUI's "Process Folder" feature to process multiple images with consistent settings.

## Troubleshooting

**Issue:** GUI window appears but buttons don't work
- **Solution:** Ensure all dependencies are installed: `pip install -r requirements.txt`

**Issue:** Preprocessing makes image worse
- **Solution:** Try disabling individual preprocessing steps to find the optimal combination

**Issue:** "Model not loaded" error in GUI
- **Solution:** Click "Load Model" button and select all three required files (config, weights, classes)

## Project Structure

```
.
├── yolo_opencv.py           # Main CLI detection script
├── image_preprocessing.py   # Preprocessing module
├── yolo_gui.py             # Interactive GUI application
├── config.json             # Configuration file
├── requirements.txt        # Python dependencies
├── yolov3.cfg             # YOLO configuration
├── yolov3.weights         # YOLO weights (download separately)
├── yolov3.txt             # Class names
└── README.md              # This file
```

## Contributing

Feel free to submit issues and enhancement requests!

## Credits

- Original YOLO implementation: [Arun Ponnusamy](http://www.arunponnusamy.com/yolo-object-detection-opencv-python.html)
- Preprocessing and GUI enhancements: This project

Checkout the object detection implementation available in [cvlib](http://cvlib.net) which enables detecting common objects in the context through a single function call `detect_common_objects()`.

(_SSD and Faster R-CNN examples will be added soon_)
