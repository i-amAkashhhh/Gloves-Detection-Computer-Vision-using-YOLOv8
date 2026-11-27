
from pathlib import Path
from ultralytics import YOLO
import torch
import shutil
import json

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path("/mnt/c/Users/hp/Downloads/glove_detection_assessment_starter")
DATASET = ROOT / "datasets/gloves_merged/data.yaml"
PRETRAINED_MODEL = ROOT / "yolov8n.pt"
EXPERIMENT_DIR = ROOT / "experiments"
BACKUP_DIR = ROOT / "model_backups"
EXPERIMENT_NAME = "yolov8n_merged_v1"

# ==========================================
# TRAINING CONFIGURATION
# ==========================================

EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 8
DEVICE = 0
SEED = 42

# ==========================================
# VERIFY FILES
# ==========================================

assert DATASET.exists(), f"Dataset not found: {DATASET}"
assert PRETRAINED_MODEL.exists(), (f"Pretrained model not found: {PRETRAINED_MODEL}")
assert torch.cuda.is_available(), "CUDA GPU unavailable"
print("GPU:", torch.cuda.get_device_name(0))
print("Dataset:", DATASET)
print("Pretrained model:", PRETRAINED_MODEL)

# ==========================================
# LOAD MODEL
# ==========================================
model = YOLO(str(PRETRAINED_MODEL))
print("\n========== MODEL SUMMARY ==========")
model.info(detailed=True, imgsz=IMAGE_SIZE)

# ==========================================
# FINE-TUNING
# ==========================================

model.train(
    data=str(DATASET),
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,

    optimizer="AdamW",
    lr0=0.0005,
    lrf=0.01,
    weight_decay=0.0005,

    patience=15,
    seed=SEED,

    # Controlled data augmentation
    degrees=10.0,
    translate=0.1,
    scale=0.3,
    fliplr=0.5,
    flipud=0.0,
    hsv_h=0.01,
    hsv_s=0.3,
    hsv_v=0.3,
    mosaic=0.5,
    mixup=0.0,
    close_mosaic=10,

    plots=True,
    save=True,

    project=str(EXPERIMENT_DIR),
    name=EXPERIMENT_NAME, exist_ok=False)
# ==========================================
# FIND TRAINED MODEL
# ==========================================

SAVE_DIR = Path(model.trainer.save_dir)
BEST_MODEL = SAVE_DIR / "weights/best.pt"
LAST_MODEL = SAVE_DIR / "weights/last.pt"

print("\nTraining directory:", SAVE_DIR)
if not BEST_MODEL.exists():
    raise FileNotFoundError(BEST_MODEL)

# ==========================================
# BACKUP BEST MODEL
# ==========================================

BACKUP_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_PATH = BACKUP_DIR / f"{SAVE_DIR.name}_best.pt"
shutil.copy2(BEST_MODEL, BACKUP_PATH)
print("Best model:", BEST_MODEL)
print("Backup model:", BACKUP_PATH)

# ==========================================
# SAVE MODEL ARCHITECTURE
# ==========================================

best_model = YOLO(str(BEST_MODEL))

with open(
    SAVE_DIR / "model_summary.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("YOLOv8n Glove Detection Architecture\n\n")
    f.write(str(best_model.model))
    f.write("\n\n")
    f.write(f"Class names: {best_model.names}\n")
    f.write(
        f"Parameters: "
        f"{sum(p.numel() for p in best_model.model.parameters()):,}\n")
# ==========================================
# TEST EVALUATION
# ==========================================

print("\n========== TEST EVALUATION ==========")
metrics = best_model.val(
    data=str(DATASET),
    split="test",
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,
    plots=True,
    project=str(SAVE_DIR),
    name="test_evaluation",
    exist_ok=True)

test_results = {
    "precision": float(metrics.box.mp),
    "recall": float(metrics.box.mr),
    "mAP50": float(metrics.box.map50),
    "mAP50_95": float(metrics.box.map)}
with open(
    SAVE_DIR / "test_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(test_results, f, indent=4)
print("\n========== FINAL RESULTS ==========")

for key, value in test_results.items():
    print(f"{key}: {value:.4f}")

print("\nTraining CSV:", SAVE_DIR / "results.csv")
print("Training charts:", SAVE_DIR / "results.png")
print("Test plots:", SAVE_DIR / "test_evaluation")
print("Best checkpoint:", BEST_MODEL)
print("Backup:", BACKUP_PATH)
