"""
Interactive GUI for YOLOv3 Object Detection with Preprocessing
Provides a user-friendly interface for configuring and running object detection.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import json
import os
import time
import threading
from typing import Optional, Dict, List

# Import preprocessing module with error handling
try:
    from image_preprocessing import ImagePreprocessor
    PREPROCESSING_AVAILABLE = True
except ImportError:
    PREPROCESSING_AVAILABLE = False
    print("Warning: image_preprocessing module not found. Preprocessing features will be disabled.")
    ImagePreprocessor = None


class YOLOGui:
    """
    Interactive GUI application for YOLO object detection with preprocessing.
    """
    
    def __init__(self, root):
        """Initialize the GUI application."""
        self.root = root
        self.root.title("YOLOv3 Object Detection - Interactive GUI")
        
        # Load configuration
        self.load_config()
        
        # GUI state variables
        self.current_image_path = None
        self.original_image = None
        self.processed_image = None
        self.annotated_image = None
        self.detection_results = None
        self.batch_files = []
        self.processing = False
        
        # Model paths (to be set by user)
        self.config_path = None
        self.weights_path = None
        self.classes_path = None
        self.net = None
        self.classes = None
        
        # Setup GUI
        self.setup_gui()
        self.setup_menu()
        
        # Set minimum window size
        self.root.minsize(1200, 700)
        
        # Initialize preprocessor if available
        if PREPROCESSING_AVAILABLE:
            self.preprocessor = ImagePreprocessor(self.config.get('preprocessing', {}))
        else:
            self.preprocessor = None
            messagebox.showwarning(
                "Preprocessing Unavailable",
                "Image preprocessing module not found. Preprocessing features will be disabled."
            )
    
    def load_config(self):
        """Load configuration from config.json."""
        try:
            with open('config.json', 'r') as f:
                self.config = json.load(f)
        except FileNotFoundError:
            # Default configuration
            self.config = {
                'detection': {
                    'confidence_threshold': 0.5,
                    'nms_threshold': 0.4,
                    'show_boxes': True,
                    'show_confidence': True
                },
                'preprocessing': {
                    'enabled': False,
                    'clahe_enabled': True,
                    'noise_reduction_enabled': True,
                    'auto_brightness_enabled': True,
                    'quality_threshold': 30
                },
                'gui': {
                    'preview_width': 400,
                    'preview_height': 400
                }
            }
    
    def save_config(self):
        """Save current configuration to config.json."""
        try:
            with open('config.json', 'w') as f:
                json.dump(self.config, f, indent=2)
            messagebox.showinfo("Success", "Configuration saved successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save configuration: {str(e)}")
    
    def setup_menu(self):
        """Create menu bar."""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Open Image", command=self.browse_image)
        file_menu.add_command(label="Open Folder", command=self.browse_folder)
        file_menu.add_command(label="Load Model Files", command=self.load_model_files)
        file_menu.add_separator()
        file_menu.add_command(label="Save Configuration", command=self.save_config)
        file_menu.add_command(label="Load Configuration", command=self.load_config_file)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Edit menu
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Edit", menu=edit_menu)
        edit_menu.add_command(label="Reset to Defaults", command=self.reset_to_defaults)
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Zoom In", command=lambda: self.zoom_preview(1.2))
        view_menu.add_command(label="Zoom Out", command=lambda: self.zoom_preview(0.8))
        view_menu.add_command(label="Fit to Window", command=self.fit_preview)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="Usage Instructions", command=self.show_help)
        help_menu.add_command(label="About", command=self.show_about)
    
    def setup_gui(self):
        """Setup the main GUI layout."""
        # Top toolbar
        toolbar = ttk.Frame(self.root)
        toolbar.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        
        ttk.Button(toolbar, text="Browse Image", command=self.browse_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Browse Video", command=self.browse_video).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Process Folder", command=self.browse_folder).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Load Model", command=self.load_model_files).pack(side=tk.LEFT, padx=2)
        
        # Main content area
        content = ttk.Frame(self.root)
        content.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left panel - Original image preview
        left_panel = ttk.LabelFrame(content, text="Original Image")
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        
        self.original_canvas = tk.Canvas(left_panel, bg='gray')
        self.original_canvas.pack(fill=tk.BOTH, expand=True)
        
        # Middle panel - Processed image preview
        middle_panel = ttk.LabelFrame(content, text="Processed/Annotated Image")
        middle_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        
        self.processed_canvas = tk.Canvas(middle_panel, bg='gray')
        self.processed_canvas.pack(fill=tk.BOTH, expand=True)
        
        # Right panel - Controls
        right_panel = ttk.LabelFrame(content, text="Controls")
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=2)
        
        # Confidence threshold
        ttk.Label(right_panel, text="Confidence Threshold:").pack(anchor=tk.W, padx=5, pady=(5, 0))
        self.confidence_var = tk.DoubleVar(value=self.config['detection']['confidence_threshold'])
        confidence_frame = ttk.Frame(right_panel)
        confidence_frame.pack(fill=tk.X, padx=5, pady=2)
        self.confidence_slider = ttk.Scale(
            confidence_frame,
            from_=0.0,
            to=1.0,
            variable=self.confidence_var,
            orient=tk.HORIZONTAL,
            command=self.update_confidence_label
        )
        self.confidence_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.confidence_label = ttk.Label(confidence_frame, text="0.50")
        self.confidence_label.pack(side=tk.LEFT, padx=5)
        
        # NMS threshold
        ttk.Label(right_panel, text="NMS Threshold:").pack(anchor=tk.W, padx=5, pady=(10, 0))
        self.nms_var = tk.DoubleVar(value=self.config['detection']['nms_threshold'])
        nms_frame = ttk.Frame(right_panel)
        nms_frame.pack(fill=tk.X, padx=5, pady=2)
        self.nms_slider = ttk.Scale(
            nms_frame,
            from_=0.0,
            to=1.0,
            variable=self.nms_var,
            orient=tk.HORIZONTAL,
            command=self.update_nms_label
        )
        self.nms_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.nms_label = ttk.Label(nms_frame, text="0.40")
        self.nms_label.pack(side=tk.LEFT, padx=5)
        
        # Preprocessing options
        ttk.Separator(right_panel, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=5, pady=10)
        ttk.Label(right_panel, text="Preprocessing Options:", font=('', 10, 'bold')).pack(anchor=tk.W, padx=5)
        
        self.preprocess_enabled_var = tk.BooleanVar(value=self.config['preprocessing']['enabled'])
        ttk.Checkbutton(
            right_panel,
            text="Enable Preprocessing",
            variable=self.preprocess_enabled_var
        ).pack(anchor=tk.W, padx=5, pady=2)
        
        self.clahe_var = tk.BooleanVar(value=self.config['preprocessing']['clahe_enabled'])
        ttk.Checkbutton(
            right_panel,
            text="CLAHE Enhancement",
            variable=self.clahe_var
        ).pack(anchor=tk.W, padx=20, pady=2)
        
        self.noise_var = tk.BooleanVar(value=self.config['preprocessing']['noise_reduction_enabled'])
        ttk.Checkbutton(
            right_panel,
            text="Noise Reduction",
            variable=self.noise_var
        ).pack(anchor=tk.W, padx=20, pady=2)
        
        self.brightness_var = tk.BooleanVar(value=self.config['preprocessing']['auto_brightness_enabled'])
        ttk.Checkbutton(
            right_panel,
            text="Auto Brightness",
            variable=self.brightness_var
        ).pack(anchor=tk.W, padx=20, pady=2)
        
        # Quality threshold
        ttk.Label(right_panel, text="Quality Threshold:").pack(anchor=tk.W, padx=5, pady=(10, 0))
        self.quality_var = tk.DoubleVar(value=self.config['preprocessing']['quality_threshold'])
        quality_frame = ttk.Frame(right_panel)
        quality_frame.pack(fill=tk.X, padx=5, pady=2)
        self.quality_slider = ttk.Scale(
            quality_frame,
            from_=0,
            to=100,
            variable=self.quality_var,
            orient=tk.HORIZONTAL,
            command=self.update_quality_label
        )
        self.quality_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.quality_label = ttk.Label(quality_frame, text="30")
        self.quality_label.pack(side=tk.LEFT, padx=5)
        
        # Action buttons
        ttk.Separator(right_panel, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=5, pady=10)
        
        ttk.Button(right_panel, text="Process Image", command=self.process_current_image).pack(
            fill=tk.X, padx=5, pady=2
        )
        ttk.Button(right_panel, text="Save Configuration", command=self.save_current_config).pack(
            fill=tk.X, padx=5, pady=2
        )
        ttk.Button(right_panel, text="Reset to Defaults", command=self.reset_to_defaults).pack(
            fill=tk.X, padx=5, pady=2
        )
        
        # Bottom panel - Results
        bottom_panel = ttk.LabelFrame(self.root, text="Detection Results")
        bottom_panel.pack(side=tk.BOTTOM, fill=tk.BOTH, padx=5, pady=5)
        
        self.results_text = tk.Text(bottom_panel, height=6, wrap=tk.WORD)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Scrollbar for results
        scrollbar = ttk.Scrollbar(self.results_text)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.results_text.yview)
    
    def update_confidence_label(self, value):
        """Update confidence threshold label."""
        self.confidence_label.config(text=f"{float(value):.2f}")
    
    def update_nms_label(self, value):
        """Update NMS threshold label."""
        self.nms_label.config(text=f"{float(value):.2f}")
    
    def update_quality_label(self, value):
        """Update quality threshold label."""
        self.quality_label.config(text=f"{int(float(value))}")
    
    def browse_image(self):
        """Browse and load an image file."""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.load_image(file_path)
    
    def browse_video(self):
        """Browse and load a video file."""
        file_path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            messagebox.showinfo("Info", "Video processing is not yet implemented in this version.")
    
    def browse_folder(self):
        """Browse and load multiple images from a folder."""
        folder_path = filedialog.askdirectory(title="Select Folder")
        
        if folder_path:
            # Find all image files in folder
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                image_files.extend(
                    [os.path.join(folder_path, f) for f in os.listdir(folder_path)
                     if f.lower().endswith(ext[1:])]
                )
            
            if image_files:
                self.batch_files = image_files
                messagebox.showinfo("Info", f"Found {len(image_files)} images. Ready for batch processing.")
                # Load first image
                self.load_image(image_files[0])
            else:
                messagebox.showwarning("Warning", "No image files found in the selected folder.")
    
    def load_model_files(self):
        """Load YOLO model configuration, weights, and classes."""
        # Select config file
        config_path = filedialog.askopenfilename(
            title="Select YOLO Config File",
            filetypes=[("Config files", "*.cfg"), ("All files", "*.*")]
        )
        if not config_path:
            return
        
        # Select weights file
        weights_path = filedialog.askopenfilename(
            title="Select YOLO Weights File",
            filetypes=[("Weights files", "*.weights"), ("All files", "*.*")]
        )
        if not weights_path:
            return
        
        # Select classes file
        classes_path = filedialog.askopenfilename(
            title="Select Classes File",
            filetypes=[("Text files", "*.txt *.names"), ("All files", "*.*")]
        )
        if not classes_path:
            return
        
        try:
            # Load YOLO network
            self.net = cv2.dnn.readNet(weights_path, config_path)
            
            # Load classes
            with open(classes_path, 'r') as f:
                self.classes = [line.strip() for line in f.readlines()]
            
            # Store paths
            self.config_path = config_path
            self.weights_path = weights_path
            self.classes_path = classes_path
            
            messagebox.showinfo("Success", "YOLO model loaded successfully!")
            self.log_result("Model loaded successfully.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
    
    def load_image(self, file_path):
        """Load and display an image."""
        try:
            # Load with OpenCV
            self.original_image = cv2.imread(file_path)
            if self.original_image is None:
                raise ValueError("Failed to load image")
            
            self.current_image_path = file_path
            self.processed_image = None
            self.annotated_image = None
            
            # Display original image
            self.display_image(self.original_image, self.original_canvas)
            
            # Clear processed canvas
            self.processed_canvas.delete("all")
            
            # Log
            self.log_result(f"Loaded image: {os.path.basename(file_path)}")
            self.log_result(f"Image size: {self.original_image.shape[1]}x{self.original_image.shape[0]}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {str(e)}")
    
    def display_image(self, image, canvas):
        """Display an OpenCV image on a canvas."""
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get canvas size
        canvas.update()
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        
        # Resize image to fit canvas
        img_height, img_width = image_rgb.shape[:2]
        scale = min(canvas_width / img_width, canvas_height / img_height)
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        
        resized = cv2.resize(image_rgb, (new_width, new_height))
        
        # Convert to PIL Image
        pil_image = Image.fromarray(resized)
        
        # Convert to PhotoImage
        photo = ImageTk.PhotoImage(pil_image)
        
        # Display on canvas
        canvas.delete("all")
        canvas.create_image(canvas_width // 2, canvas_height // 2, image=photo, anchor=tk.CENTER)
        
        # Keep a reference to prevent garbage collection
        canvas.image = photo
    
    def process_current_image(self):
        """Process the currently loaded image."""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        if self.net is None:
            messagebox.showwarning("Warning", "Please load YOLO model files first.")
            return
        
        # Run in separate thread to keep GUI responsive
        threading.Thread(target=self._process_image_thread, daemon=True).start()
    
    def _process_image_thread(self):
        """Process image in separate thread."""
        try:
            start_time = time.time()
            
            image = self.original_image.copy()
            
            # Apply preprocessing if enabled
            preprocess_report = None
            if self.preprocess_enabled_var.get():
                if self.preprocessor is None:
                    self.log_result("Warning: Preprocessing requested but not available")
                else:
                    self.log_result("\nApplying preprocessing...")
                    
                    # Update preprocessor config
                    self.preprocessor.config.update({
                        'clahe_enabled': self.clahe_var.get(),
                        'noise_reduction_enabled': self.noise_var.get(),
                        'auto_brightness_enabled': self.brightness_var.get(),
                        'quality_threshold': self.quality_var.get()
                    })
                    
                    image, preprocess_report = self.preprocessor.preprocess(image)
                    
                    if preprocess_report.get('rejected', False):
                        self.log_result(f"Image rejected: {preprocess_report['reason']}")
                        return
                    
                    self.log_result(f"Quality score: {preprocess_report['final_quality']['overall_score']:.1f}/100")
            
            # Run YOLO detection
            self.log_result("Running object detection...")
            detections = self.run_yolo_detection(image)
            
            # Draw detections
            annotated = image.copy()
            detection_summary = {}
            
            for det in detections:
                class_name = det['class']
                confidence = det['confidence']
                x, y, w, h = det['box']
                
                # Count detections by class
                if class_name not in detection_summary:
                    detection_summary[class_name] = 0
                detection_summary[class_name] += 1
                
                # Draw bounding box
                color = self.get_class_color(det['class_id'])
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
                
                # Draw label
                label = f"{class_name}: {confidence:.2f}"
                cv2.putText(
                    annotated,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )
            
            # Display annotated image
            self.annotated_image = annotated
            self.root.after(0, self.display_image, annotated, self.processed_canvas)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Display results
            self.log_result("\n=== Detection Results ===")
            if detection_summary:
                for class_name, count in detection_summary.items():
                    self.log_result(f"• {count} {class_name}(s) detected")
            else:
                self.log_result("No objects detected")
            
            if preprocess_report:
                self.log_result(f"\nQuality Score: {preprocess_report['final_quality']['overall_score']:.1f}/100")
            
            self.log_result(f"Processing Time: {processing_time:.2f}s")
            
        except Exception as e:
            self.root.after(0, messagebox.showerror, "Error", f"Processing failed: {str(e)}")
            self.log_result(f"Error: {str(e)}")
    
    def run_yolo_detection(self, image):
        """Run YOLO detection on image."""
        Height, Width = image.shape[:2]
        scale = 0.00392
        
        # Create blob
        blob = cv2.dnn.blobFromImage(
            image,
            scale,
            (416, 416),
            (0, 0, 0),
            swapRB=True,
            crop=False
        )
        
        # Forward pass
        self.net.setInput(blob)
        outs = self.net.forward(self.get_output_layers())
        
        # Parse detections
        class_ids = []
        confidences = []
        boxes = []
        
        conf_threshold = self.confidence_var.get()
        nms_threshold = self.nms_var.get()
        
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
        
        # Apply NMS
        indices = cv2.dnn.NMSBoxes(
            boxes,
            confidences,
            conf_threshold,
            nms_threshold
        )
        
        # Prepare results
        detections = []
        for i in indices:
            i = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
            detections.append({
                'class_id': class_ids[i],
                'class': self.classes[class_ids[i]],
                'confidence': confidences[i],
                'box': boxes[i]
            })
        
        return detections
    
    def get_output_layers(self):
        """Get YOLO output layer names."""
        layer_names = self.net.getLayerNames()
        try:
            return [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        except (TypeError, IndexError):
            # Handle different OpenCV versions
            return [layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]
    
    def get_class_color(self, class_id):
        """Get consistent color for a class."""
        np.random.seed(class_id)
        color = tuple(map(int, np.random.uniform(0, 255, 3)))
        return color
    
    def log_result(self, message):
        """Log a message to the results panel."""
        def _log():
            self.results_text.insert(tk.END, message + "\n")
            self.results_text.see(tk.END)
        
        self.root.after(0, _log)
    
    def save_current_config(self):
        """Save current GUI settings to config."""
        self.config['detection']['confidence_threshold'] = self.confidence_var.get()
        self.config['detection']['nms_threshold'] = self.nms_var.get()
        self.config['preprocessing']['enabled'] = self.preprocess_enabled_var.get()
        self.config['preprocessing']['clahe_enabled'] = self.clahe_var.get()
        self.config['preprocessing']['noise_reduction_enabled'] = self.noise_var.get()
        self.config['preprocessing']['auto_brightness_enabled'] = self.brightness_var.get()
        self.config['preprocessing']['quality_threshold'] = self.quality_var.get()
        
        self.save_config()
    
    def load_config_file(self):
        """Load configuration from a file."""
        file_path = filedialog.askopenfilename(
            title="Load Configuration",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    self.config = json.load(f)
                
                # Update GUI controls
                self.confidence_var.set(self.config['detection']['confidence_threshold'])
                self.nms_var.set(self.config['detection']['nms_threshold'])
                self.preprocess_enabled_var.set(self.config['preprocessing']['enabled'])
                self.clahe_var.set(self.config['preprocessing']['clahe_enabled'])
                self.noise_var.set(self.config['preprocessing']['noise_reduction_enabled'])
                self.brightness_var.set(self.config['preprocessing']['auto_brightness_enabled'])
                self.quality_var.set(self.config['preprocessing']['quality_threshold'])
                
                messagebox.showinfo("Success", "Configuration loaded successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load configuration: {str(e)}")
    
    def reset_to_defaults(self):
        """Reset all settings to defaults."""
        self.confidence_var.set(0.5)
        self.nms_var.set(0.4)
        self.preprocess_enabled_var.set(False)
        self.clahe_var.set(True)
        self.noise_var.set(True)
        self.brightness_var.set(True)
        self.quality_var.set(30)
        
        messagebox.showinfo("Success", "Settings reset to defaults!")
    
    def zoom_preview(self, factor):
        """Zoom preview images."""
        messagebox.showinfo("Info", "Zoom functionality is not yet implemented.")
    
    def fit_preview(self):
        """Fit preview images to window."""
        if self.original_image is not None:
            self.display_image(self.original_image, self.original_canvas)
        if self.annotated_image is not None:
            self.display_image(self.annotated_image, self.processed_canvas)
    
    def show_help(self):
        """Show usage instructions."""
        help_text = """
YOLOv3 Object Detection GUI - Usage Instructions

1. Load Model Files:
   - Click 'Load Model' button
   - Select YOLO config file (.cfg)
   - Select YOLO weights file (.weights)
   - Select classes file (.txt)

2. Load Image:
   - Click 'Browse Image' to load a single image
   - Click 'Process Folder' to load multiple images

3. Adjust Settings:
   - Use sliders to adjust confidence and NMS thresholds
   - Enable preprocessing options as needed
   - Adjust quality threshold for preprocessing

4. Process Image:
   - Click 'Process Image' button
   - View results in the bottom panel
   - Annotated image appears in the right preview

5. Save Configuration:
   - Click 'Save Configuration' to save current settings
   - Use File > Load Configuration to load saved settings

For more information, visit the GitHub repository.
        """
        
        help_window = tk.Toplevel(self.root)
        help_window.title("Usage Instructions")
        help_window.geometry("600x400")
        
        text = tk.Text(help_window, wrap=tk.WORD, padx=10, pady=10)
        text.pack(fill=tk.BOTH, expand=True)
        text.insert(tk.END, help_text)
        text.config(state=tk.DISABLED)
    
    def show_about(self):
        """Show about dialog."""
        about_text = """
YOLOv3 Object Detection GUI
Version 1.0

Interactive GUI for YOLO object detection with
advanced image preprocessing capabilities.

Features:
• Real-time parameter adjustment
• Image preprocessing pipeline
• Batch processing support
• Configuration management

Developed for enhanced object detection accuracy.
        """
        messagebox.showinfo("About", about_text)


def main():
    """Main entry point for the GUI application."""
    root = tk.Tk()
    app = YOLOGui(root)
    root.mainloop()


if __name__ == '__main__':
    main()
