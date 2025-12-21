#############################################
# Object Detection - YOLOv3 - OpenCV (Fixed)
# Based on: Arun Ponnusamy (2018)
# Fixes: Windows paths, imread(None), safety checks
# Enhanced with image preprocessing support
#############################################

import cv2
import argparse
import numpy as np
import os
import sys

# Import preprocessing module if available
try:
    from image_preprocessing import ImagePreprocessor
    PREPROCESSING_AVAILABLE = True
except ImportError:
    PREPROCESSING_AVAILABLE = False
    print("Warning: image_preprocessing module not found. Preprocessing disabled.")

# -----------------------------
# Argument parsing
# -----------------------------
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True, help="Path to input image")
ap.add_argument("-c", "--config", required=True, help="Path to YOLO config file")
ap.add_argument("-w", "--weights", required=True, help="Path to YOLO weights file")
ap.add_argument("-cl", "--classes", required=True, help="Path to class names file")
ap.add_argument("--preprocess", action="store_true", help="Enable image preprocessing before detection")
ap.add_argument("--show-quality", action="store_true", help="Show image quality metrics")
args = ap.parse_args()

# -----------------------------
# Resolve absolute paths (CRITICAL on Windows)
# -----------------------------
image_path   = os.path.abspath(args.image)
config_path  = os.path.abspath(args.config)
weights_path = os.path.abspath(args.weights)
classes_path = os.path.abspath(args.classes)

# -----------------------------
# Validate files exist
# -----------------------------
for path, name in [
    (image_path, "Image"),
    (config_path, "YOLO config"),
    (weights_path, "YOLO weights"),
    (classes_path, "Classes file")
]:
    if not os.path.isfile(path):
        print(f"ERROR: {name} not found -> {path}")
        sys.exit(1)

# -----------------------------
# Load image safely
# -----------------------------
image_data = np.fromfile(image_path, dtype=np.uint8)
image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)

if image is None:
    print("ERROR: OpenCV failed to decode the image.")
    sys.exit(1)

# -----------------------------
# Apply preprocessing if enabled
# -----------------------------
if args.preprocess and PREPROCESSING_AVAILABLE:
    print("Applying image preprocessing...")
    preprocessor = ImagePreprocessor()
    
    # Show initial quality if requested
    if args.show_quality:
        initial_quality = preprocessor.assess_quality(image)
        print(f"Initial quality score: {initial_quality['overall_score']:.1f}/100")
        print(f"Blur score: {initial_quality['blur_score']:.2f}")
        print(f"Brightness: {initial_quality['brightness']['mean']:.1f} ({initial_quality['brightness']['category']})")
    
    # Preprocess image
    processed_image, report = preprocessor.preprocess(image)
    
    if report.get('rejected', False):
        print(f"ERROR: Image rejected - {report['reason']}")
        print(f"Quality score: {report['initial_quality']['overall_score']:.1f}/100")
        sys.exit(1)
    
    # Use preprocessed image for detection
    image = processed_image
    
    print(f"Preprocessing complete. Quality improved by {report['improvement']} points.")
    print(f"Final quality score: {report['final_quality']['overall_score']:.1f}/100")
elif args.preprocess and not PREPROCESSING_AVAILABLE:
    print("WARNING: Preprocessing requested but module not available. Continuing without preprocessing.")

Height, Width = image.shape[:2]
scale = 0.00392

# -----------------------------
# Load class labels
# -----------------------------
with open(classes_path, "r") as f:
    classes = [line.strip() for line in f.readlines()]

COLORS = np.random.uniform(0, 255, size=(len(classes), 3))

# -----------------------------
# Load YOLO network
# -----------------------------
net = cv2.dnn.readNet(weights_path, config_path)

# -----------------------------
# Get output layers
# -----------------------------
def get_output_layers(net):
    layer_names = net.getLayerNames()
    try:
        return [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    except:
        return [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]

# -----------------------------
# Draw prediction
# -----------------------------
def draw_prediction(img, class_id, confidence, x, y, x_plus_w, y_plus_h):
    label = f"{classes[class_id]}: {confidence:.2f}"
    color = COLORS[class_id]

    cv2.rectangle(img, (x, y), (x_plus_w, y_plus_h), color, 2)
    cv2.putText(
        img,
        label,
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )

# -----------------------------
# Create blob & forward pass
# -----------------------------
blob = cv2.dnn.blobFromImage(
    image,
    scale,
    (416, 416),
    (0, 0, 0),
    swapRB=True,
    crop=False
)

net.setInput(blob)
outs = net.forward(get_output_layers(net))

# -----------------------------
# Parse detections
# -----------------------------
class_ids = []
confidences = []
boxes = []

conf_threshold = 0.5
nms_threshold = 0.4

for out in outs:
    for detection in out:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        if confidence > conf_threshold:
            center_x = int(detection[0] * Width)
            center_y = int(detection[1] * Height)
            w = int(detection[2] * Width)
            h = int(detection[3] * Height)

            x = int(center_x - w / 2)
            y = int(center_y - h / 2)

            boxes.append([x, y, w, h])
            confidences.append(float(confidence))
            class_ids.append(class_id)

# -----------------------------
# Non-max suppression
# -----------------------------
indices = cv2.dnn.NMSBoxes(
    boxes,
    confidences,
    conf_threshold,
    nms_threshold
)

for i in indices:
    i = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
    box = boxes[i]
    x, y, w, h = box
    draw_prediction(
        image,
        class_ids[i],
        confidences[i],
        x,
        y,
        x + w,
        y + h
    )

# -----------------------------
# Show & save output
# -----------------------------
cv2.imshow("YOLO Object Detection", image)
cv2.imwrite("object-detection.jpg", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
