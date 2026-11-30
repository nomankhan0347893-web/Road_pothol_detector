# Road Pothole Detection System using YOLOv8

An AI-powered system designed to analyze road images and detect potholes using a fine-tuned YOLOv8n (nano) model, complete with a professional, interactive Streamlit web dashboard.

---

## 🌎 Real World Use Case
According to municipal data, road potholes are a leading cause of vehicle damage, traffic congestion, and severe road accidents. 
This system enables:
- **Automated Surveying**: Municipalities can mount cameras on patrol or public vehicles to scan road conditions automatically.
- **Maintenance Prioritization**: Quantifies road damage based on detection counts and severity levels to allocate road repair budgets efficiently.
- **Reporting Systems**: Citizens or road inspectors can upload photos of damaged roads to trigger automatic reporting with precise detection data.

---

## 🛠️ Tech Stack
- **Deep Learning Model**: Ultralytics YOLOv8 (specifically `yolov8n.pt` base model)
- **Computer Vision**: OpenCV (image loading, color space transformations, annotations)
- **Programming Language**: Python 3.10+
- **Deep Learning Framework**: PyTorch (with optional CUDA support for GPU training)
- **Web App Interface**: Streamlit (with custom dark-themed UI components)
- **Data Manipulation**: NumPy, Pandas, Pillow, PyYAML, lxml

---

## 📁 Folder Structure
```
road_pothole_detection/
├── app.py                     # Streamlit Web Application
├── train.py                   # YOLOv8 Fine-tuning Script
├── prepare_dataset.py         # Pascal VOC XML annotation to YOLO text format converter
├── data.yaml                  # YOLOv8 dataset configuration file
├── requirements.txt           # Python project dependencies
├── README.md                  # Project documentation and guide
├── dataset/                   # Prepared training and validation dataset
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── models/
│   └── best.pt                # Auto-saved best model weights after training
└── utils/
    └── detection_utils.py     # Image inference, custom annotation, and summary metrics
```

---

## ⚙️ Detection Thresholds Explanation
- **Confidence Threshold**: The minimum score required for the model to classify a region as a pothole. Increasing this reduces false positives, but might miss smaller/shallower potholes. (Default: `0.25`)
- **Intersection over Union (IOU) Threshold**: Used during Non-Maximum Suppression (NMS) to eliminate duplicate overlapping bounding boxes for the same pothole. Higher values allow boxes to overlap more, while lower values merge overlapping boxes. (Default: `0.45`)

---

## ⚠️ Severity Levels Explanation
Detections are analyzed to output one of the following severity ratings based on pothole counts:
- **None**: 0 potholes. Road is in good condition.
- **Low**: 1-2 potholes. Normal road degradation; monitor condition.
- **Medium**: 3-5 potholes. Maintenance recommended.
- **High**: 6+ potholes. Immediate road repair required to prevent accidents.

---

## 🚀 Installation & Usage

### Step 1: Install Dependencies
Run the following command to install the required libraries:
```bash
pip install -r requirements.txt
```

### Step 2: Download the Dataset
1. Download the pothole dataset from Kaggle: [Pothole Detection Dataset](https://www.kaggle.com/datasets/andrewmvd/pothole-detection).
2. Extract the contents into a folder named `raw_dataset` inside the `road_pothole_detection/` directory:
   - Place all images inside `raw_dataset/images/`
   - Place all XML annotations inside `raw_dataset/annotations/`

### Step 3: Run Dataset Preparation
Convert Pascal VOC annotations to YOLO format and split the data (80% train, 20% validation) by running:
```bash
python prepare_dataset.py
```

### Step 4: Fine-tune the YOLOv8 Model
Train the model on your prepared dataset. The script will automatically check for GPU acceleration (CUDA) and auto-copy the best weights (`best.pt`) to the `models/` directory:
```bash
python train.py
```

### Step 5: Start the Streamlit Web Application
Launch the interactive dashboard to upload images and perform detections:
```bash
streamlit run app.py
```

---

## 🔧 Common Issues and Fixes

### 1. Model Not Found Error
* **Symptom**: Streamlit app displays `❌ Model Not Found` error.
* **Fix**: Ensure you have successfully run `python train.py` and that the file `models/best.pt` has been created.

### 2. No Potholes Detected
* **Symptom**: Potholes are clearly visible in the image but the model detects nothing.
* **Fix**: Adjust the **Confidence Threshold** slider in the Streamlit sidebar downwards (e.g. to `0.15` or `0.20`) to allow lower confidence detections to be visualized.

### 3. PyTorch CUDA Out of Memory (OOM) Error
* **Symptom**: System runs out of GPU memory during model training.
* **Fix**: Open `train.py` and reduce the `batch` size parameter inside the `model.train()` call (e.g., set `batch=8` or `batch=4` instead of `16`).

### 4. XML Parsing / Missing File Warning
* **Symptom**: `prepare_dataset.py` warns about missing image files.
* **Fix**: Ensure your Kaggle files are structured exactly as `raw_dataset/images` and `raw_dataset/annotations` and contain matching filenames.
