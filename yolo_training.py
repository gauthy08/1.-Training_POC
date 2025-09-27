import os
from pathlib import Path
import shutil
import yaml
from ultralytics import YOLO
import random

def prepare_yolo_dataset(cvat_export_path="cvat_data"):
    """
    Bereitet CVAT Export für YOLOv8 Training vor
    """
    
    # Pfade
    cvat_path = Path(cvat_export_path)
    data_path = cvat_path / "obj_train_data"
    
    # 1. Check was wir haben
    images = list(data_path.glob("*.jpg")) + list(data_path.glob("*.png"))
    labels = list(data_path.glob("*.txt"))
    
    print(f"✓ Gefunden: {len(images)} Bilder, {len(labels)} Label-Dateien")
    
    # 2. Erstelle YOLOv8 Struktur
    dataset_path = Path("yolo_dataset")
    (dataset_path / "train" / "images").mkdir(parents=True, exist_ok=True)
    (dataset_path / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (dataset_path / "val" / "images").mkdir(parents=True, exist_ok=True)
    (dataset_path / "val" / "labels").mkdir(parents=True, exist_ok=True)
    
    # 3. Teile Daten auf (80% train, 20% val)
    image_list = sorted(images)
    random.shuffle(image_list)
    
    split_idx = int(len(image_list) * 0.8)
    train_images = image_list[:split_idx]
    val_images = image_list[split_idx:]
    
    # 4. Kopiere Dateien
    print("\n📁 Kopiere Trainingsdaten...")
    for img in train_images:
        # Bild kopieren
        shutil.copy(img, dataset_path / "train" / "images" / img.name)
        # Label kopieren (gleicher Name, .txt)
        label_file = img.with_suffix('.txt')
        if label_file.exists():
            shutil.copy(label_file, dataset_path / "train" / "labels" / label_file.name)
    
    print("📁 Kopiere Validierungsdaten...")
    for img in val_images:
        shutil.copy(img, dataset_path / "val" / "images" / img.name)
        label_file = img.with_suffix('.txt')
        if label_file.exists():
            shutil.copy(label_file, dataset_path / "val" / "labels" / label_file.name)
    
    print(f"\n✓ Aufgeteilt: {len(train_images)} Training, {len(val_images)} Validation")
    
    # 5. Erstelle data.yaml
    # Lese Klassennamen aus obj.names
    with open(cvat_path / "obj.names", 'r') as f:
        class_names = [line.strip() for line in f.readlines()]
    
    data_yaml = {
        'path': str(dataset_path.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'names': {i: name for i, name in enumerate(class_names)}
    }
    
    yaml_file = dataset_path / 'data.yaml'
    with open(yaml_file, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"✓ data.yaml erstellt mit Klassen: {class_names}")
    
    return dataset_path, yaml_file

def train_yolo_poc(data_yaml_path):
    """
    Startet YOLOv8 Training - Optimiert für POC
    """
    print("\n" + "="*50)
    print("🚀 STARTE YOLOV8 TRAINING")
    print("="*50 + "\n")
    
    # YOLOv8n = nano (kleinste, schnellste Version)
    model = YOLO('yolov8n.pt')
    
    # Training mit POC-optimierten Settings
    results = model.train(
        data=str(data_yaml_path),
        epochs=50,              # 50 Epochen für bessere Ergebnisse
        imgsz=640,              # Standard Bildgröße
        batch=8,                # Kleine Batch Size (erhöhe auf 16/32 wenn genug GPU RAM)
        patience=10,            # Early Stopping nach 10 Epochen ohne Verbesserung
        save=True,
        device=0,               # GPU 0 (ändere zu 'cpu' wenn keine GPU)
        project='skydiving_yolo',
        name='run1',
        exist_ok=True,
        verbose=True,
        
        # Zusätzliche Optimierungen
        amp=True,               # Mixed Precision für schnelleres Training
        cache=True,             # Cache Bilder im RAM für Speed
        workers=4,              # Parallel data loading
        
        # Augmentation (hilft bei wenig Daten!)
        hsv_h=0.015,           # Hue augmentation
        hsv_s=0.7,             # Saturation augmentation  
        hsv_v=0.4,             # Value augmentation
        degrees=10,            # Rotation
        translate=0.1,         # Translation
        scale=0.5,             # Scale
        flipud=0.0,            # Kein vertikaler Flip (Himmel muss oben bleiben!)
        fliplr=0.5,            # 50% horizontaler Flip
        mosaic=1.0,            # Mosaic augmentation
    )
    
    print("\n" + "="*50)
    print("✅ TRAINING ABGESCHLOSSEN!")
    print("="*50)
    print(f"\n📁 Modell gespeichert in: skydiving_yolo/run1/")
    print(f"   → Best Weights: skydiving_yolo/run1/weights/best.pt")
    print(f"   → Last Weights: skydiving_yolo/run1/weights/last.pt")
    
    return model

def test_on_image(model_path="skydiving_yolo/run1/weights/best.pt"):
    """
    Schnelltest auf einem Bild
    """
    model = YOLO(model_path)
    
    # Teste auf einem Validierungsbild
    test_img = list(Path("yolo_dataset/val/images").glob("*.jpg"))[0]
    
    results = model(test_img, save=True, conf=0.25)
    print(f"\n✅ Test-Bild verarbeitet! Output in: runs/detect/")
    
    # Zeige Detections
    for r in results:
        boxes = r.boxes
        if boxes is not None:
            for box in boxes:
                cls = int(box.cls)
                conf = float(box.conf)
                print(f"   Detected: {model.names[cls]} (conf: {conf:.2f})")

# ============ HAUPTPROGRAMM ============
if __name__ == "__main__":
    
    # SCHRITT 1: Dataset vorbereiten
    print("📊 SCHRITT 1: Dataset Vorbereitung\n")
    dataset_path, yaml_path = prepare_yolo_dataset("cvat_data")
    
    print("\n" + "-"*50)
    input("\n⏸️  Dataset vorbereitet! Drücke ENTER um Training zu starten...")
    
    # SCHRITT 2: Training
    print("\n📊 SCHRITT 2: Model Training\n")
    model = train_yolo_poc(yaml_path)
    
    # SCHRITT 3: Quick Test
    print("\n📊 SCHRITT 3: Quick Test\n")
    test_on_image()
    
    print("\n🎉 FERTIG! Dein erstes YOLOv8 Modell ist trainiert!")
    print("\nNächste Schritte:")
    print("1. Check die Trainings-Plots in: skydiving_yolo/run1/")
    print("2. Teste auf einem Video mit:")
    print("   model = YOLO('skydiving_yolo/run1/weights/best.pt')")
    print("   model('dein_video.mp4', save=True)")