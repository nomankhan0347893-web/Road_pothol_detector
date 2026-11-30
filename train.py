import os
import shutil
import sys
import torch
from ultralytics import YOLO

# Force UTF-8 encoding for console output on Windows to prevent Emoji crashes
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def check_gpu():
    """Check GPU availability and print status."""
    print("Checking GPU availability...")
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        print(f"✅ CUDA GPU is available: {device_name}")
        return "cuda"
    else:
        print("⚠️ CUDA GPU not found. Training will run on CPU (this might be slow).")
        return "cpu"

def train_model():
    # Set working directory to the script's directory if run from elsewhere
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # 1. Check GPU
    device = check_gpu()
    
    # Check that data.yaml exists
    if not os.path.exists("data.yaml"):
        print("Error: data.yaml not found in the current directory.")
        print("Please run prepare_dataset.py first or ensure data.yaml is created.")
        return

    # Check that dataset folder exists and has training images
    dataset_train_img = os.path.join("dataset", "images", "train")
    if not os.path.exists(dataset_train_img) or not os.listdir(dataset_train_img):
        print(f"Error: No training images found in '{dataset_train_img}'.")
        print("Please run prepare_dataset.py to prepare the dataset before training.")
        return
    
    # Check if a previous checkpoint exists to resume from
    last_checkpoint = os.path.join("runs", "detect", "runs", "pothole_detector", "weights", "last.pt")
    if os.path.exists(last_checkpoint):
        print(f"Found existing checkpoint at {last_checkpoint}")
        print("Resuming training from last checkpoint...")
        try:
            model = YOLO(last_checkpoint)
            results = model.train(
                resume=True
            )
            print("Training resumed and completed!")
        except Exception as e:
            print(f"Error resuming from checkpoint: {e}")
            print("Starting fresh training instead...")
            model = None
    else:
        model = None

    # Fresh training if no checkpoint or resume failed
    if model is None or not os.path.exists(last_checkpoint):
        # 2. Load base model
        print("Loading base model YOLOv8n...")
        try:
            model = YOLO("yolov8n.pt")
        except Exception as e:
            print(f"Error loading base YOLOv8n model: {e}")
            return

        # 3. Train the model
        print("Starting training on pothole dataset (50 epochs)...")
        try:
            results = model.train(
                data="data.yaml",
                epochs=50,
                imgsz=640,
                batch=16,
                device=device,
                project="runs",
                name="pothole_detector",
                exist_ok=True,
                verbose=True
            )
            print("Training completed successfully!")
        except Exception as e:
            print(f"Error occurred during training: {e}")
            print("If you encountered out of memory errors, try reducing the batch size (e.g., batch=8) in train.py.")
            return

    # 4. Save best weights — check both possible run paths
    best_weights_path = os.path.join("runs", "detect", "runs", "pothole_detector", "weights", "best.pt")
    if not os.path.exists(best_weights_path):
        # fallback path
        best_weights_path = os.path.join("runs", "pothole_detector", "weights", "best.pt")
    
    target_dir = "models"
    target_path = os.path.join(target_dir, "best.pt")
    
    if os.path.exists(best_weights_path):
        try:
            os.makedirs(target_dir, exist_ok=True)
            shutil.copy(best_weights_path, target_path)
            print(f"Best model saved to {target_path}")
        except Exception as e:
            print(f"Error copying best weights to {target_path}: {e}")
    else:
        print(f"Error: Best weights file not found at {best_weights_path}")
        return

    # 5. Print training summary
    print("\n" + "="*40)
    print("TRAINING SUMMARY")
    print("="*40)
    
    # Try parsing results from validation or results.csv
    map50 = None
    map50_95 = None
    best_epoch = None
    
    results_csv = os.path.join("runs", "detect", "runs", "pothole_detector", "results.csv")
    if not os.path.exists(results_csv):
        results_csv = os.path.join("runs", "pothole_detector", "results.csv")
    if os.path.exists(results_csv):
        try:
            with open(results_csv, "r") as f:
                lines = [line.strip().split(",") for line in f.readlines() if line.strip()]
            
            if len(lines) > 1:
                header = lines[0]
                # Find indices for relevant columns
                # YOLOv8 CSV column headers usually contain:
                # epoch, train/box_loss, ..., val/box_loss, ..., metrics/mAP50(B), metrics/mAP50-95(B)
                epoch_idx = -1
                map50_idx = -1
                map95_idx = -1
                
                for idx, col in enumerate(header):
                    col_clean = col.strip()
                    if col_clean == "epoch":
                        epoch_idx = idx
                    elif "metrics/mAP50(B)" in col_clean or "mAP50" in col_clean:
                        if map50_idx == -1 or "95" not in col_clean:
                            map50_idx = idx
                    elif "metrics/mAP50-95(B)" in col_clean or "mAP50-95" in col_clean:
                        map95_idx = idx

                # If columns found, extract the metrics
                if map50_idx != -1 and map95_idx != -1:
                    max_map50 = -1.0
                    best_ep = -1
                    
                    # Skip header
                    for row in lines[1:]:
                        if len(row) > max(map50_idx, map95_idx, epoch_idx):
                            try:
                                ep = int(row[epoch_idx].strip()) if epoch_idx != -1 else len(row)
                                val_map50 = float(row[map50_idx].strip())
                                val_map95 = float(row[map95_idx].strip())
                                
                                if val_map50 > max_map50:
                                    max_map50 = val_map50
                                    best_ep = ep
                                    
                                # Keep track of last row as final metrics
                                map50 = val_map50
                                map50_95 = val_map95
                            except ValueError:
                                continue
                    
                    if best_ep != -1:
                        best_epoch = best_ep
        except Exception as e:
            print(f"Could not parse results.csv for summary: {e}")

    # Fallback/Validation if results.csv parsing was not successful
    if map50 is None:
        try:
            print("Evaluating model on validation dataset to get metrics...")
            val_results = model.val(data="data.yaml", device=device)
            map50 = val_results.box.map50
            map50_95 = val_results.box.map
            best_epoch = "Available in training logs/results.csv"
        except Exception as e:
            print(f"Error evaluating model on validation data: {e}")
            map50 = "N/A"
            map50_95 = "N/A"
            best_epoch = "N/A"

    print(f"Final mAP50: {map50}")
    print(f"Final mAP50-95: {map50_95}")
    print(f"Best epoch: {best_epoch}")
    print("="*40 + "\n")

if __name__ == "__main__":
    train_model()
