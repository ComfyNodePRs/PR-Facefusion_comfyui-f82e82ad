# FaceFusion ComfyUI Nodes

Advanced face swapping nodes for ComfyUI with local face detection and selection.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone <your-repo> facefusion-comfyui
cd facefusion-comfyui
pip install -r requirements.txt
```

Restart ComfyUI.

## Nodes

### Basic API Nodes
- **FF API: Swap Face (Image)** - Basic face swapping, supports multiple source images
- **FF API: Swap Face (Video)** - Video face swapping with parallel processing

### Advanced Nodes
- **FF: Advanced Swap Face (Image/Video)** - With face selection modes (one/many/reference)
- **FF: Face Detector** - Detect faces, returns FACE_DATA with coordinates/embeddings
- **FF: Face Swap Applier** - Apply swap to specific detected face by index
- **FF: Visualize Faces** - Debug tool showing bounding boxes and landmarks
- **FF: Pixel Boost** - Enhancement (1x/2x/4x)

## Face Selection Modes

- **one**: Select single face by position (after sorting)
- **many**: Select all detected faces
- **reference**: Match faces to reference image by similarity

## Example Workflows

### Basic Swap
```
Source Image → Swap Face Image ← Target Image → Preview
```

### With Face Detection
```
Target Image → Face Detector → Visualize Faces → Preview (debug)
                    ↓
Source Image → Face Swap Applier → Preview (result)
```

### Reference Matching
```
Source → Advanced Swap ← Target
Reference ↗     ↓
            Preview
```

## Parameters

- **face_selector_mode**: one/many/reference
- **face_position**: Which face to select (0 = first)
- **sort_order**: large-small, left-right, top-bottom, best-worst, etc.
- **score_threshold**: Detection confidence (0.0-1.0, default: 0.5)
- **reference_face_distance**: Similarity threshold (0.4-0.8, default: 0.6)

## Models

Face detection models auto-download on first use:
- SCRFD 2.5G (~3MB) - Face detection
- ArcFace W600K-R50 (~166MB) - Face recognition

Stored in `models/` directory.

## API Token

Get free token from https://facefusion.io or use '0' for free tier.

## Credits

- FaceFusion API: https://facefusion.io
- InsightFace: Face detection models
