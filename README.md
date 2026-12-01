# License Plate Recognition

**English** · [简体中文](README.zh.md)

A Chinese license plate recognition pipeline that runs on a desktop or a Raspberry Pi. It finds the plate with a YOLO detector, straightens it, and reads the characters with PaddleOCR.

## How it works

```text
input image / camera photo
        │
        ▼
 1. Detect    YOLO (ultralytics) finds the plate's bounding box
        │
        ▼
 2. Correct   Grayscale + binarize + Hough lines → median angle → rotate plate level
        │
        ▼
 3. Read      PaddleOCR recognizes the plate text
        │
        ▼
 result drawn on the original image
```

| Module | Role |
| --- | --- |
| `license_plate_locate/LicensePlateDetector.py` | Loads the YOLO weights, detects and crops the plate |
| `license_plate_locate/LicensePlateAdjuster.py` | Estimates the tilt with a Hough transform and rotates the plate |
| `license_plate_recognition_PaddleOCR/LicensePlateRecognizor.py` | Runs PaddleOCR on the corrected plate |
| `license_plate_characters_segment/LicensePlateSegmenter.py` | Contour-based segmentation into 7 characters (24×44 px each), an alternative to whole-plate OCR |
| `main.py` | Command-line pipeline for a single image |
| `UI.py` | Tkinter GUI: pick a file or take a photo with the Pi camera, then recognize |

## Project structure

```text
.
├─ main.py                               # single-image pipeline
├─ UI.py                                 # Tkinter GUI (Raspberry Pi camera)
├─ license_plate_locate/                 # detection + angle correction
├─ license_plate_characters_segment/     # character segmentation
├─ license_plate_recognition_PaddleOCR/  # OCR
└─ model/
   ├─ best.pt                            # YOLO plate detector weights
   └─ final_character_recognition_model.h5
```

## Getting started

Requires Python 3.8+.

```bash
pip install ultralytics opencv-python numpy paddlepaddle paddleocr pillow
```

### Command line

Open `main.py` and set `model_path` and `input_image_path` to your own paths (for example `model/best.pt`), then run:

```bash
python main.py
```

A window shows the image with the detected plate box and the recognized text.

### GUI on Raspberry Pi

`UI.py` uses the Pi camera through `picamera`, so it needs a Raspberry Pi with the camera enabled:

```bash
pip install picamera
python UI.py
```

Use the buttons to load an image file or take a photo with the camera, then run recognition. The result appears in the window.
