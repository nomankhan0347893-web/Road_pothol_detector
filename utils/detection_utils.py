import os
import cv2
import numpy as np
from ultralytics import YOLO

def load_model(model_path='models/best.pt'):
    """
    Load YOLO model from path.
    Print class names.
    Return model object.
    Raise FileNotFoundError if file not found.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at path: {model_path}")
    
    print(f"Loading YOLO model from {model_path}...")
    try:
        model = YOLO(model_path)
        # Access and print class names
        class_names = model.names
        print(f"Model classes loaded: {class_names}")
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load YOLO model: {e}")

def run_detection(model, image_np, conf_threshold=0.25, iou_threshold=0.45):
    """
    Run YOLO inference on numpy image (assumed BGR format, standard OpenCV format).
    Apply confidence and IOU thresholds.
    Return list of dicts:
    [
      {
        'bbox': [x1, y1, x2, y2],
        'confidence': float,
        'class_name': 'pothole',
        'class_id': 0
      }
     ]
    """
    try:
        # Run inference
        # conf and iou can be supplied directly to the model call
        results = model(image_np, conf=conf_threshold, iou=iou_threshold, verbose=False)
        
        detections = []
        if len(results) == 0:
            return detections
            
        result = results[0]
        boxes = result.boxes
        
        for box in boxes:
            # Coordinates in pixel space (x1, y1, x2, y2)
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            conf = float(box.conf[0].cpu().item())
            cls_id = int(box.cls[0].cpu().item())
            class_name = model.names[cls_id] if hasattr(model, 'names') and cls_id in model.names else 'pothole'
            
            detections.append({
                'bbox': xyxy,
                'confidence': conf,
                'class_name': class_name,
                'class_id': cls_id
            })
            
        return detections
    except Exception as e:
        print(f"Error in run_detection: {e}")
        return []

def draw_detections(image_np, detections):
    """
    For each detection draw:
    - Filled semi-transparent red rectangle inside bbox (alpha=0.2)
    - Solid red border (thickness=3): color (0, 0, 255)
    - Label above box: "Pothole: 87.3%" in white text
    - Black filled background behind label text
    Return annotated image as numpy BGR array.
    """
    # Create a copy to work on
    annotated = image_np.copy()
    
    # 1. Draw filled semi-transparent red rectangles (alpha=0.2)
    overlay = annotated.copy()
    for det in detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
        
    # Apply alpha blending
    cv2.addWeighted(overlay, 0.2, annotated, 0.8, 0, annotated)
    
    # 2. Draw solid borders and labels
    for det in detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        
        # Solid red border
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
        
        # Label above box: "Pothole: 87.3%" in white text
        label_text = f"Pothole: {det['confidence'] * 100:.1f}%"
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)
        
        # Adjust label position if near the top border
        label_y = y1 - 10 if y1 - 10 > text_h else y1 + text_h + 10
        
        # Coordinates for black filled background behind label text
        bg_x1 = x1
        bg_y1 = label_y - text_h - 4
        bg_x2 = x1 + text_w + 6
        bg_y2 = label_y + baseline - 2
        
        # Ensure coordinates are within image boundaries
        h, w = annotated.shape[:2]
        bg_x1 = max(0, min(w - 1, bg_x1))
        bg_y1 = max(0, min(h - 1, bg_y1))
        bg_x2 = max(0, min(w - 1, bg_x2))
        bg_y2 = max(0, min(h - 1, bg_y2))
        
        # Draw background
        cv2.rectangle(annotated, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
        
        # Draw text inside background
        text_y = label_y - 2
        cv2.putText(annotated, label_text, (x1 + 3, text_y), font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)
        
    return annotated

def get_detection_summary(detections, image_shape):
    """
    Return dict:
    {
      'total_potholes': int,
      'avg_confidence': float,
      'max_confidence': float,
      'min_confidence': float,
      'severity': str,    # "Low" / "Medium" / "High" / "None"
      'coverage_percent': float  # % of image area covered by potholes
    }
    Severity logic:
    0 potholes -> "None"
    1-2 -> "Low"
    3-5 -> "Medium"
    6+ -> "High"
    Coverage: sum of all bbox areas / total image area * 100
    """
    total_potholes = len(detections)
    
    if total_potholes == 0:
        return {
            'total_potholes': 0,
            'avg_confidence': 0.0,
            'max_confidence': 0.0,
            'min_confidence': 0.0,
            'severity': 'None',
            'coverage_percent': 0.0
        }
        
    confidences = [det['confidence'] for det in detections]
    avg_confidence = (sum(confidences) / total_potholes) * 100.0
    max_confidence = max(confidences) * 100.0
    min_confidence = min(confidences) * 100.0
    
    # Severity logic
    if total_potholes == 0:
        severity = "None"
    elif total_potholes <= 2:
        severity = "Low"
    elif total_potholes <= 5:
        severity = "Medium"
    else:
        severity = "High"
        
    # Coverage calculation
    total_area = image_shape[0] * image_shape[1]
    pothole_area = 0.0
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        area = (x2 - x1) * (y2 - y1)
        pothole_area += area
        
    coverage_percent = (pothole_area / total_area) * 100.0 if total_area > 0 else 0.0
    
    return {
        'total_potholes': total_potholes,
        'avg_confidence': avg_confidence,
        'max_confidence': max_confidence,
        'min_confidence': min_confidence,
        'severity': severity,
        'coverage_percent': coverage_percent
    }
