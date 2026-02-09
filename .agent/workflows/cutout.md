---
description: Auto-cutout product images from white backgrounds with high-quality masks
---

# Product Image Background Removal Workflow

## Overview
Automatically remove backgrounds from product images photographed on white using OpenCV with GrabCut refinement.

## One-time Setup

1. Navigate to project and create virtual environment:
```bash
cd "/Users/mac/Desktop/project 1"
python3 -m venv venv
source venv/bin/activate
```

// turbo
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Single Image (Auto-detect multiple objects)
```bash
python cutout_tool.py products.jpg
```
Output: `products_cutout_01.png`, `products_cutout_02.png`, etc.

### Custom Output Name
```bash
python cutout_tool.py input.jpg -o output.png
```
Output: `output_01.png`, `output_02.png`...

### Batch Process Folder
```bash
python cutout_tool.py /path/to/product_photos/
```
Output: Cutouts saved to `/path/to/product_photos/cutouts/`

### Options
| Flag | Description |
|------|-------------|
| `--mode` | Output style: `crop` (default, rectangle with original bg) or `mask` (strict transparent bg). |
| `-p, --padding` | Pixels of extra space around the object (default: 50). |
| `-t` | Ignored (kept for backward compatibility). |

## Web Interface (Gradio)
For a visual, interactive experience:
```bash
python app.py
```
This launches a browser interface where you can:
1. Upload an image.
2. Visualize detected bounding boxes.
3. See individual cutouts.
4. Download all results as a ZIP file.

### Examples
```bash
# Default: AI-detected rectangular crop with 50px padding
python cutout_tool.py product.jpg

# Strict AI background removal (transparent PNG)
python cutout_tool.py product.jpg --mode mask

# Wider crop
python cutout_tool.py product.jpg --padding 100
```

## How It Works
1. **AI Inference**: The tool uses the **U2Net** deep learning model (automatically downloaded on first use) to generate a high-precision alpha mask of the image.
2. **Object Detection**: It analyzes the AI mask to find distinct objects, even if they are close together.
3. **Smart Cropping**: It crops each detected object with a configurable padding.
4. **Output**: Saves each object as a separate high-quality image.

