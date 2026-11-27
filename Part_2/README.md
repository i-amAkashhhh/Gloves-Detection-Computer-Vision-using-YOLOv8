
# Glove Detection Using YOLOv8 and ONNX Runtime (C++)

## Project Overview

This project detects gloved and bare hands in images using a
fine-tuned YOLOv8n object detection model.

The model was trained in Python using Ultralytics YOLOv8 and
exported to ONNX format. The C++ application uses ONNX Runtime
for inference and OpenCV for image preprocessing, bounding box
visualization, and saving annotated images.

## Detection Classes

- 0: gloved_hand
- 1: bare_hand

## Requirements

- Ubuntu (WSL)
- C++17-compatible compiler (g++)
- CMake 3.16 or newer
- OpenCV development libraries
- ONNX Runtime C++ SDK 1.22.0

## Model

Model file: model_backups/yolov8n_best.onnx

Model architecture: YOLOv8n
Input tensor: [1, 3, 640, 640]
Output tensor: [1, 6, 8400]

The ONNX model is already trained and does not require retraining.

## Dataset

Dataset directory: datasets/gloves_Dataset

Test images are loaded from:

datasets/gloves_Dataset/test/images

The current C++ program processes the first five JPG test images.

## Implementation

The application performs the following operations:

1. Loads the ONNX model using ONNX Runtime.
2. Reads JPG images using OpenCV.
3. Resizes images with letterbox padding to 640 × 640.
4. Normalizes the RGB image and creates the input tensor.
5. Runs inference using ONNX Runtime.
6. Filters predictions using a confidence threshold of 0.25.
7. Applies non-maximum suppression (NMS) with IoU threshold 0.45.
8. Draws class labels, confidence scores, and bounding boxes.
9. Saves annotated JPG images and per-image JSON results.

## Build Instructions

Open the Ubuntu WSL terminal.

Navigate to the project:

```bash
cd /mnt/c/Users/hp/Downloads/glove_detection_assessment_starter
```

Configure the project:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/home/akash/onnxruntime-linux-x64-1.22.0
```

Compile:

```bash
cmake --build build --parallel 4
```

## Run

From the project root directory:

```bash
./build/part2
```

## Output Files

Annotated images are saved in:

output/

JSON detection results are saved in:

logs/

Each JSON file contains the input filename and a list of
detected hands with their class names, confidence scores,
and bounding box coordinates.

## Sample Test Results

The initial C++ inference run processed five test images.

- Total images processed: 5
- Total detections produced: 10
- Detections per tested image: 2

One sample output was visually inspected and showed two
correctly localized gloved hands.

These results demonstrate that ONNX inference executes
successfully. They do not represent the accuracy of the
model on the entire test dataset.

## Notes

- The C++ program performs inference only.
- Training and ONNX export were completed separately in Python.
- The current implementation uses CPU ONNX Runtime.
- Model paths and dataset paths are configured in part2_program.cpp.
- The current simplified implementation uses class-agnostic NMS.
