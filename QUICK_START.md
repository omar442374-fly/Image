# Quick Start Guide

## Installation

```bash
pip install -r requirements.txt
```

## Basic Usage

### 1. Original YOLO Detection (No Changes)
```bash
python yolo_opencv.py --image dog.jpg --config yolov3.cfg --weights yolov3.weights --classes yolov3.txt
```

### 2. YOLO Detection with Preprocessing
```bash
python yolo_opencv.py --image dog.jpg --config yolov3.cfg --weights yolov3.weights --classes yolov3.txt --preprocess
```

### 3. Show Quality Metrics
```bash
python yolo_opencv.py --image dog.jpg --config yolov3.cfg --weights yolov3.weights --classes yolov3.txt --preprocess --show-quality
```

### 4. Standalone Preprocessing Test
```bash
python image_preprocessing.py dog.jpg
```

### 5. Interactive GUI
```bash
python yolo_gui.py
```

## GUI Workflow

1. Launch GUI: `python yolo_gui.py`
2. Click "Load Model" and select:
   - Config file (yolov3.cfg)
   - Weights file (yolov3.weights)
   - Classes file (yolov3.txt)
3. Click "Browse Image" to load an image
4. Adjust settings:
   - Confidence threshold (slider)
   - NMS threshold (slider)
   - Enable/disable preprocessing options
5. Click "Process Image"
6. View results in the bottom panel

## Running Tests

```bash
python test_preprocessing.py
```

## Running Examples

```bash
python examples.py
```

## Configuration

Edit `config.json` to change default settings:
- Detection thresholds
- Preprocessing parameters
- GUI preferences
- Output options

## Troubleshooting

**Issue**: Module not found errors
- **Solution**: Run `pip install -r requirements.txt`

**Issue**: GUI doesn't start
- **Solution**: Ensure tkinter is installed (comes with Python on most systems)

**Issue**: YOLO weights file missing
- **Solution**: Download from https://pjreddie.com/media/files/yolov3.weights

## Features Summary

### Preprocessing
- ✓ CLAHE enhancement
- ✓ Auto-brightness correction
- ✓ Noise reduction (3 methods)
- ✓ Quality assessment
- ✓ Smart resizing

### GUI
- ✓ Side-by-side preview
- ✓ Interactive controls
- ✓ Batch processing
- ✓ Configuration management
- ✓ Results display

For detailed documentation, see README.md
