# FaceFusion ComfyUI

Advanced face swapping nodes for ComfyUI with **local ONNX inference** and comprehensive face detection capabilities.

## Features

✨ **Local Face Swapping** - Run completely offline with ONNX models (no API required!)  
🎯 **Multiple Swapper Models** - 9 different models (HyperSwap, INSwapper, BlendSwap, SimSwap, UniFace)  
🔍 **Advanced Face Detection** - SCRFD face detection with face selection modes  
📐 **Pixel Boost** - Process faces at higher resolutions (256×256 to 1024×1024)  
🎭 **Face Masking** - Occluder and parser models for precise control (coming soon)  
⚡ **GPU Accelerated** - CUDA support with automatic CPU fallback  
🎬 **Video Support** - Swap faces in videos with parallel processing  

---

## Installation

### Step 1: Clone the Repository

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/your-repo/Facefusion_comfyui.git
cd Facefusion_comfyui
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- `onnxruntime-gpu` or `onnxruntime` (for GPU/CPU inference)
- `opencv-python` (for image processing)
- `numpy` (for array operations)
- `torch` (ComfyUI dependency)
- `requests` (for model downloads)
- `tqdm` (for download progress bars)

**GPU Requirements (Optional but Recommended):**
- NVIDIA GPU with CUDA 11.8 or 12.x
- Install CUDA Toolkit from: https://developer.nvidia.com/cuda-downloads
- For GPU support: `pip install onnxruntime-gpu`

### Step 3: Restart ComfyUI

```bash
# Stop ComfyUI if running, then start it again
python main.py
```

The nodes will appear in the **Add Node** menu under:
- `FaceFusion API` (API-based nodes)
- `FaceFusion` (Local inference nodes)

---

## Quick Start

### Basic Face Swap (Local - Recommended)

1. **Load Images**: Add two "Load Image" nodes
   - One for source face (the face you want to use)
   - One for target image (where to place the face)

2. **Add Face Swap Node**: `FF: Advanced Swap Face (Image)`
   - Connect source to `source_images`
   - Connect target to `target_image`
   - **Set `api_token` to `-1`** (enables local inference - this is the default!)
   - Choose model: `hyperswap_1c_256` (recommended)
   - Set pixel boost: `512x512` (good quality/speed balance)

3. **Preview Result**: Connect output to "Preview Image"

4. **Run!** First time will download the model (~200MB), then swap faces locally

### Example Workflow

```
┌──────────────┐
│ Load Image   │ (source face)
│ source.jpg   │
└──────┬───────┘
       │
       ▼
┌──────────────────────────────┐
│ FF: Advanced Swap Face       │
│                              │
│ api_token: -1    (LOCAL!)    │
│ model: hyperswap_1c_256      │
│ pixel_boost: 512x512         │
│ face_occluder: xseg_1        │
│ face_parser: bisenet_34      │
└──────┬───────────────────────┘
       │
       ▼  ┌──────────────┐
       └──┤ Load Image   │ (target image)
          │ target.jpg   │
          └──────┬───────┘
                 │
                 ▼
          ┌──────────────┐
          │ Preview Image│
          └──────────────┘
```

---

## Nodes Reference

### Face Swapping Nodes

#### 1. SwapFaceImage
**Basic face swapping for images**

**Inputs:**
- `source_images` - Source face image(s)
- `target_image` - Target image
- `api_token` - Set to `-1` for local, or API token for cloud
- `face_swapper_model` - Model selection (hyperswap_1a/1b/1c)

**Use Case:** Simple, quick face swaps

---

#### 2. AdvancedSwapFaceImage ⭐ (Recommended)
**Advanced face swapping with full control**

**Inputs:**
- `source_images` - Source face image(s)
- `target_image` - Target image
- `api_token` - `-1` for local (default), or API token
- `face_swapper_model` - Model choice
- `pixel_boost` - Resolution (256×256, 512×512, 768×768, 1024×1024)
- `face_occluder_model` - Occlusion detection (xseg_1/2/3)
- `face_parser_model` - Face parsing (bisenet_resnet_18/34)
- `face_selector_mode` - How to select faces (one/many/reference)
- `face_position` - Which face to use (0 = first/largest)
- `score_threshold` - Detection confidence (0.0-1.0)

**Optional:**
- `reference_image` - For reference mode
- `reference_face_distance` - Similarity threshold (0.0-1.0)

**Use Case:** Production-quality swaps with fine control

---

#### 3. AdvancedSwapFaceVideo
**Video face swapping**

Same parameters as AdvancedSwapFaceImage, plus:
- `max_workers` - Parallel processing threads (4-16)

**Use Case:** Batch process video frames

---

#### 4. FaceSwapApplier
**Apply swap to specific detected face**

**Inputs:**
- `source_images` - Source face
- `target_face_data` - From Face Detector node
- `api_token` - `-1` for local
- `face_swapper_model` - Model choice
- `pixel_boost` - Resolution
- `face_occluder_model` - Occlusion model
- `face_parser_model` - Parser model
- `face_index` - Which detected face to swap (0 = first)

**Use Case:** Precise control when swapping specific faces

---

### Detection & Utility Nodes

#### 5. FaceDetectorNode
**Detect and analyze faces**

**Inputs:**
- `image` - Image to detect faces in
- `face_detector_model` - Detector (scrfd/retinaface/yolo_face/yunet)
- `face_selector_mode` - Selection mode
- `face_position` - Face index
- `sort_order` - Sorting method
- `score_threshold` - Confidence threshold

**Outputs:**
- `face_data` - Face information (bbox, landmarks, embeddings)

**Use Case:** Pre-detect faces before swapping, or for analysis

---

#### 6. FaceDataVisualizer
**Debug visualization**

**Inputs:**
- `face_data` - From Face Detector
- `draw_landmarks` - Show facial landmarks
- `draw_bbox` - Show bounding boxes

**Outputs:**
- Annotated image showing detections

**Use Case:** Debug face detection, verify which faces are found

---

#### 7. PixelBoostNode
**Configure pixel boost**

**Inputs:**
- `image` - Pass-through
- `pixel_boost` - Resolution setting

**Outputs:**
- `image` - Pass-through
- `pixel_boost_setting` - Setting string

**Use Case:** Set pixel boost configuration for downstream nodes

---

## Face Swapper Models

| Model | Quality | Speed | VRAM | Best For |
|-------|---------|-------|------|----------|
| **hyperswap_1c_256** ⭐ | Excellent | Fast | 2GB | **Recommended default** |
| hyperswap_1b_256 | Very Good | Fast | 2GB | Balanced |
| hyperswap_1a_256 | Good | Fast | 2GB | Fast processing |
| inswapper_128 | Good | Very Fast | 1.5GB | Speed priority |
| inswapper_128_fp16 | Good | Fastest | 1GB | RTX GPUs, maximum speed |
| blendswap_256 | Good | Medium | 2GB | Natural blending |
| simswap_256 | Good | Medium | 2GB | Identity preservation |
| simswap_unofficial_512 | Very Good | Slow | 3GB | High quality |
| uniface_256 | Good | Medium | 2GB | Unified approach |

**Download:** Models auto-download on first use (~100-500MB each)  
**Location:** `custom_nodes/Facefusion_comfyui/models/`

---

## Pixel Boost Explained

Pixel boost processes faces at higher resolutions for better quality:

| Resolution | Quality | Speed | VRAM | Patches |
|------------|---------|-------|------|---------|
| 256×256 | Base | Fastest | Low | 1 (1×1) |
| **512×512** ⭐ | Good | Fast | Medium | 4 (2×2) |
| 768×768 | Better | Medium | High | 9 (3×3) |
| 1024×1024 | Best | Slow | Very High | 16 (4×4) |

**How it works:**
1. Face is cropped at target resolution (e.g., 512×512)
2. Split into patches matching model size (256×256)
3. Each patch processed separately
4. Patches merged back for high-quality result

**Recommendation:** Use **512×512** for best balance of quality and speed

---

## Face Selection Modes

### Mode: `one`
Select a single face by position after sorting

**Example:**
```python
face_selector_mode = 'one'
face_position = 0  # First face
sort_order = 'large-small'  # Largest face first
```

### Mode: `many`
Swap all detected faces

**Example:**
```python
face_selector_mode = 'many'
# All faces in target will be swapped
```

### Mode: `reference`
Match faces similar to reference image

**Example:**
```python
face_selector_mode = 'reference'
reference_image = <reference face>
reference_face_distance = 0.6  # Similarity threshold
```

---

## Sort Orders

- `large-small` - Biggest face first (default)
- `small-large` - Smallest face first
- `left-right` - Left to right
- `right-left` - Right to left
- `top-bottom` - Top to bottom
- `bottom-top` - Bottom to top
- `best-worst` - Highest detection score first
- `worst-best` - Lowest detection score first

---

## Local vs API Mode

### Local Inference (Recommended) ⭐

**Set `api_token = "-1"`** (this is the default)

**Pros:**
- ✅ Completely offline
- ✅ No usage limits
- ✅ Full privacy
- ✅ Pixel boost works
- ✅ Faster with GPU

**Cons:**
- ❌ Requires GPU for best speed (CPU works but slower)
- ❌ Models need to be downloaded first
- ❌ Uses local VRAM/RAM

### API Mode

**Set `api_token = "your_api_token"`**

**Pros:**
- ✅ No GPU required
- ✅ No model downloads
- ✅ Works on any device

**Cons:**
- ❌ Requires internet
- ❌ API rate limits
- ❌ Costs may apply
- ❌ Limited pixel boost options

**Get API Token:** https://facefusion.io

---

## Performance Tips

### For Best Speed 🚀

1. Use GPU (CUDA) - 10-50× faster than CPU
2. Lower pixel boost (256×256 or 512×512)
3. Use faster models (inswapper_128_fp16, hyperswap_1a)
4. Lower score_threshold for faster detection
5. Use `face_selector_mode='one'` instead of 'many'

### For Best Quality ✨

1. Higher pixel boost (768×768 or 1024×1024)
2. Better models (hyperswap_1c_256, simswap_unofficial_512)
3. Higher score_threshold (0.7-0.9) for better face filtering
4. Use face_occluder and face_parser models (when implemented)
5. Match source and target face angles

### For Video 🎬

1. Balance quality and speed (512×512 pixel boost)
2. Use parallel processing (max_workers: 4-8)
3. Use faster models for long videos
4. Consider GPU with ≥6GB VRAM

---

## Troubleshooting

### Models Won't Download

**Problem:** Download fails or hangs

**Solutions:**
1. Check internet connection
2. Verify firewall/antivirus settings
3. Try manual download:
   - Download from: https://github.com/facefusion/facefusion-assets/releases/
   - Place in: `custom_nodes/Facefusion_comfyui/models/`
4. Check disk space (need ~500MB per model)

### CUDA/GPU Not Working

**Problem:** "CUDAExecutionProvider not available"

**Solutions:**
1. Install/update NVIDIA drivers
2. Install CUDA Toolkit (11.8 or 12.x)
3. Reinstall: `pip uninstall onnxruntime-gpu && pip install onnxruntime-gpu`
4. Check: `nvidia-smi` command works
5. CPU fallback works automatically (but slower)

### Out of Memory

**Problem:** CUDA out of memory error

**Solutions:**
1. Lower pixel boost (256×256 or 512×512)
2. Process fewer faces (mode='one' instead of 'many')
3. Use smaller model (inswapper_128_fp16)
4. Close other GPU applications
5. Reduce batch size for video processing

### No Faces Detected

**Problem:** "No faces detected in image"

**Solutions:**
1. Lower `score_threshold` (try 0.3-0.4)
2. Check image quality and lighting
3. Ensure face is clearly visible (not too small/blurry)
4. Try different face_detector_model
5. Check console for detection scores

### Poor Quality Results

**Problem:** Swapped face looks unnatural

**Solutions:**
1. Increase pixel boost (768×768 or 1024×1024)
2. Try different swapper models
3. Match source and target face angles/lighting
4. Use higher resolution source images
5. Adjust score_threshold for better face detection

---

## Advanced Workflows

### Multi-Face Swap

Swap all faces in group photo:
```
Source → Advanced Swap Face (mode='many') ← Target
                    ↓
                Preview
```

### Reference-Based Swap

Swap only faces similar to reference:
```
Source → Advanced Swap Face ← Target
Reference ↗ (mode='reference')
                    ↓
                Preview
```

### Selective Face Swap

Swap only specific face by index:
```
Target → Face Detector → Visualize (preview)
              ↓
Source → Face Swap Applier (face_index=1)
              ↓
          Preview
```

### Video Processing Pipeline

```
Source Image → ┐
               ├─→ Advanced Swap Video ← Target Video
Settings ────→ ┘   (max_workers=8)
                           ↓
                    Save Video
```

---

## System Requirements

### Minimum
- CPU: Any modern processor
- RAM: 8GB
- Storage: 5GB free space
- OS: Windows 10/11, Linux, macOS

### Recommended
- CPU: Multi-core processor (4+ cores)
- RAM: 16GB
- GPU: NVIDIA GPU with 4GB+ VRAM
- Storage: 10GB free space (for models)
- OS: Windows 10/11 with CUDA support

### Optimal
- CPU: High-end multi-core (8+ cores)
- RAM: 32GB
- GPU: NVIDIA RTX GPU with 8GB+ VRAM
- Storage: SSD with 20GB+ free
- OS: Windows 11 or Linux with latest CUDA

---

## Model Files

Models are automatically downloaded and stored in:
```
custom_nodes/Facefusion_comfyui/models/
├── scrfd_2.5g.onnx              (~3MB)
├── arcface_w600k_r50.onnx       (~166MB)
├── hyperswap_1c_256.onnx        (~230MB)
├── inswapper_128.onnx           (~130MB)
└── ... other models as needed
```

**Total storage:** ~2-3GB for all models

---

## FAQ

**Q: Do I need an API token?**  
A: No! Local inference is now the default (api_token="-1"). API is optional.

**Q: Which model should I use?**  
A: Start with `hyperswap_1c_256` - it has the best quality/speed balance.

**Q: How long does processing take?**  
A: With GPU: ~100-200ms per face. With CPU: ~2-5 seconds per face.

**Q: Can I use this commercially?**  
A: Check individual model licenses. Most are for non-commercial use.

**Q: Does this work offline?**  
A: Yes! After models are downloaded, no internet needed.

**Q: How much VRAM do I need?**  
A: Minimum 2GB for basic swapping, 4-6GB recommended for high quality.

**Q: Can I add custom models?**  
A: Yes! Place ONNX models in the models directory with proper naming.

**Q: Is my data sent anywhere?**  
A: No, when using local inference (api_token="-1"), everything runs on your computer.

---

## Credits

- **FaceFusion**: Original face swapping technology - https://github.com/facefusion/facefusion
- **InsightFace**: Face detection and recognition models
- **ComfyUI**: Node-based UI framework
- **ONNX Runtime**: Model inference engine

---

## License

This project is provided as-is. Please respect the licenses of individual models:
- InsightFace models: Non-commercial use
- HyperSwap models: Check vendor license
- Other models: See respective licenses

---

## Support & Contributing

- **Issues**: Report bugs and request features on GitHub
- **Documentation**: See additional .md files in this directory
- **Updates**: Pull latest changes regularly for improvements

---

## Changelog

### v2.0 (Current)
- ✨ Added local ONNX inference (no API required!)
- ✨ 9 face swapper models supported
- ✨ Pixel boost implementation (256×256 to 1024×1024)
- ✨ Face occluder and parser model options
- ✨ GPU acceleration with CUDA
- 🐛 Fixed face detection normalization bug
- 🎨 Cleaner console output

### v1.0 (Previous)
- Basic API-based face swapping
- Face detection and selection
- Reference face matching

---

**Ready to swap faces? Start ComfyUI and look for the FaceFusion nodes!** 🎭✨
