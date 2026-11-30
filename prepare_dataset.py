import os
import shutil
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Force UTF-8 encoding for console output on Windows to prevent Emoji crashes
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Paths as requested (updated to match user's extracted folder locations)
RAW_IMAGES_DIR = "images"
RAW_ANNOTATIONS_DIR = "annotations"

# Target dataset paths
DATASET_DIR = Path("dataset")
IMG_TRAIN_DIR = DATASET_DIR / "images" / "train"
IMG_VAL_DIR = DATASET_DIR / "images" / "val"
LBL_TRAIN_DIR = DATASET_DIR / "labels" / "train"
LBL_VAL_DIR = DATASET_DIR / "labels" / "val"

def create_directories():
    """Create directory structure for YOLO dataset."""
    for d in [IMG_TRAIN_DIR, IMG_VAL_DIR, LBL_TRAIN_DIR, LBL_VAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)

def parse_xml_annotation(xml_path):
    """
    Parse VOC XML annotation file and extract pothole annotations in YOLO format.
    Returns:
        list of tuples: (class_id, x_center, y_center, width, height)
        int: image width
        int: image height
        str: image filename
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Read size
        size_node = root.find("size")
        if size_node is None:
            return None, None, None, None
            
        width_elem = size_node.find("width")
        height_elem = size_node.find("height")
        if width_elem is None or height_elem is None:
            return None, None, None, None
            
        img_width = int(width_elem.text)
        img_height = int(height_elem.text)
        
        # In case width or height is 0 (can happen in malformed XMLs)
        if img_width <= 0 or img_height <= 0:
            return None, None, None, None

        # Read filename
        filename_elem = root.find("filename")
        filename = filename_elem.text if filename_elem is not None else None
        
        annotations = []
        for obj in root.findall("object"):
            name_elem = obj.find("name")
            if name_elem is not None and name_elem.text == "pothole":
                bndbox = obj.find("bndbox")
                if bndbox is None:
                    continue
                
                xmin = float(bndbox.find("xmin").text)
                ymin = float(bndbox.find("ymin").text)
                xmax = float(bndbox.find("xmax").text)
                ymax = float(bndbox.find("ymax").text)
                
                # Convert bounding box from VOC format to YOLO format
                x_center = (xmin + xmax) / 2.0 / img_width
                y_center = (ymin + ymax) / 2.0 / img_height
                width = (xmax - xmin) / img_width
                height = (ymax - ymin) / img_height
                
                # Clamp values to [0.0, 1.0] as YOLO format expects normalized values
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                width = max(0.0, min(1.0, width))
                height = max(0.0, min(1.0, height))
                
                class_id = 0  # pothole = 0
                annotations.append((class_id, x_center, y_center, width, height))
                
        return annotations, img_width, img_height, filename
    except Exception as e:
        print(f"Error parsing XML file {xml_path}: {e}")
        return None, None, None, None

def find_image_file(raw_images_dir, xml_base_name, xml_filename):
    """Find corresponding image file in raw_dataset/images folder."""
    # Option 1: Try using the filename parsed from the XML
    if xml_filename:
        img_path = os.path.join(raw_images_dir, xml_filename)
        if os.path.exists(img_path):
            return img_path
            
    # Option 2: Try standard image extensions based on the XML filename base
    extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
    for ext in extensions:
        img_path = os.path.join(raw_images_dir, xml_base_name + ext)
        if os.path.exists(img_path):
            return img_path
            
    return None

def main():
    print("🚀 Starting dataset preparation...")
    create_directories()
    
    if not os.path.exists(RAW_ANNOTATIONS_DIR):
        print(f"❌ Error: Annotations directory '{RAW_ANNOTATIONS_DIR}' not found.")
        print("Please place the Kaggle dataset annotations inside 'raw_dataset/annotations/' and images inside 'raw_dataset/images/'")
        return

    if not os.path.exists(RAW_IMAGES_DIR):
        print(f"❌ Error: Images directory '{RAW_IMAGES_DIR}' not found.")
        return

    xml_files = [f for f in os.listdir(RAW_ANNOTATIONS_DIR) if f.endswith('.xml')]
    print(f"Found {len(xml_files)} XML annotation files.")
    
    valid_records = []
    skipped_count = 0
    total_potholes = 0
    
    for xml_file in xml_files:
        xml_path = os.path.join(RAW_ANNOTATIONS_DIR, xml_file)
        base_name = os.path.splitext(xml_file)[0]
        
        annotations, width, height, xml_filename = parse_xml_annotation(xml_path)
        
        if not annotations:
            # Skip images with no pothole annotations
            skipped_count += 1
            continue
            
        img_path = find_image_file(RAW_IMAGES_DIR, base_name, xml_filename)
        if img_path is None:
            print(f"⚠️ Warning: Image file not found for annotation {xml_file}. Skipping.")
            skipped_count += 1
            continue
            
        valid_records.append({
            'image_path': img_path,
            'base_name': base_name,
            'extension': os.path.splitext(img_path)[1],
            'annotations': annotations
        })
        total_potholes += len(annotations)
        
    print(f"Total valid images with annotations: {len(valid_records)}")
    
    # Split dataset: 80% train, 20% val (random seed = 42)
    random.seed(42)
    random.shuffle(valid_records)
    
    split_idx = int(0.8 * len(valid_records))
    train_records = valid_records[:split_idx]
    val_records = valid_records[split_idx:]
    
    # Copy files
    def copy_records(records, img_dest_dir, lbl_dest_dir):
        for rec in records:
            # Copy image
            src_img = rec['image_path']
            dest_img = img_dest_dir / f"{rec['base_name']}{rec['extension']}"
            shutil.copy(src_img, dest_img)
            
            # Save label file in YOLO format
            dest_lbl = lbl_dest_dir / f"{rec['base_name']}.txt"
            with open(dest_lbl, "w") as f:
                for ann in rec['annotations']:
                    f.write(f"{ann[0]} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}\n")

    print("Copying training set files...")
    copy_records(train_records, IMG_TRAIN_DIR, LBL_TRAIN_DIR)
    
    print("Copying validation set files...")
    copy_records(val_records, IMG_VAL_DIR, LBL_VAL_DIR)
    
    print("\n" + "="*40)
    print("Dataset Preparation Summary:")
    print(f"Total images processed: {len(valid_records) + skipped_count}")
    print(f"Train set: {len(train_records)} images")
    print(f"Val set: {len(val_records)} images")
    print(f"Total potholes annotated: {total_potholes}")
    print(f"Skipped (no annotations): {skipped_count}")
    print("="*40 + "\n")
    print("✅ Dataset preparation completed successfully!")

if __name__ == "__main__":
    main()
