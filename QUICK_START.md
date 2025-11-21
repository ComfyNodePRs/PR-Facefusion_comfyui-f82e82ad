# Quick Start Guide - FaceFusion ComfyUI Enhanced Nodes

## What's New? 

Your FaceFusion ComfyUI project now has **8 powerful nodes** instead of just 2!

## Summary of Changes

### ✅ 1. Enhanced Existing Nodes
- **SwapFaceImage** and **SwapFaceVideo**: Now support **multiple source images**
  - You can input a batch of source images (the first will be used)
  - Great for future features like embedding averaging

### ✅ 2. New Advanced Nodes

#### **FF: Advanced Swap Face (Image/Video)**
- Everything the basic nodes do, PLUS:
  - Choose face selection mode (one/many/reference)
  - Select specific faces by position
  - Match faces to a reference image
  - Adjust detection confidence threshold

#### **FF: Face Detector**
- Detects all faces in an image locally (no API needed!)
- Outputs structured face data with bounding boxes, landmarks, and embeddings
- Supports all selection modes with sorting options
- Perfect for debugging which faces are detected

#### **FF: Face Swap Applier**
- Takes face data from Face Detector
- Swaps specific detected faces by index
- Great for complex workflows with precise control

#### **FF: Visualize Faces**
- Debug tool to see detected faces
- Draws bounding boxes and landmarks
- Shows face numbering for easy selection

#### **FF: Pixel Boost**
- Face enhancement node (placeholder for future local implementation)
- Currently API-based enhancement is applied server-side

### ✅ 3. New Features

#### **Local Face Detection**
- Uses InsightFace ONNX models (SCRFD + ArcFace)
- Automatically downloads models on first use (~176MB total)
- GPU accelerated when available
- No external API needed for detection

#### **Face Selection Modes**

1. **One Mode**: Select single face by position
   ```
   - Detect all faces
   - Sort them (large-small, left-right, etc.)
   - Pick face at position N
   ```

2. **Many Mode**: Select all faces
   ```
   - Detect all faces
   - Swap all of them
   ```

3. **Reference Mode**: Match similar faces
   ```
   - Provide reference image of target person
   - System finds matching faces in target image
   - Adjustable similarity threshold
   ```

#### **Auto Model Download**
- Models download automatically when first needed
- Progress bars show download status
- Models cached for future use

## Typical Workflows

### Workflow 1: Simple Face Swap (Like Before)
```
[Load Source] -> [FF API: Swap Face] <- [Load Target]
                        ↓
                  [Preview Image]
```
**Use Case**: Quick face swap, you don't care which face

### Workflow 2: Multiple Sources
```
[Load Image Batch] -> [FF API: Swap Face] <- [Load Target]
  (3 source faces)            ↓
                        [Preview Image]
```
**Use Case**: Average multiple source photos for better results

### Workflow 3: Select Specific Face by Position
```
[Load Source] -> [FF: Advanced Swap Face] <- [Load Target]
                 (mode: one, position: 1)
                          ↓
                    [Preview Image]
```
**Use Case**: Image has 3 faces, you want to swap only the middle one

### Workflow 4: Match Reference Face
```
[Load Source] -> [FF: Advanced Swap Face] <- [Load Target]
                 (mode: reference)        
[Load Reference] ↗   ↓
              [Preview Image]
```
**Use Case**: Target has multiple faces, swap only the one matching reference

### Workflow 5: Debug Face Detection
```
[Load Image] -> [FF: Face Detector] -> [FF: Visualize Faces]
                      ↓                       ↓
                 [Face Data]            [Preview Debug]
```
**Use Case**: See which faces are detected and their positions

### Workflow 6: Precise Face Control
```
[Load Target] -> [FF: Face Detector] ----> [FF: Visualize]
                       ↓                           ↓
                  [Face Data]                [Debug View]
                       ↓
[Load Source] -> [FF: Face Swap Applier]
                 (face_index: 2)
                       ↓
                [Preview Result]
```
**Use Case**: Detect, visualize, then swap specific face by index

## Node Categories in ComfyUI

When you open ComfyUI, you'll find nodes in these categories:

- **FaceFusion API**: Original API-based nodes (updated)
  - FF API: Swap Face (Image)
  - FF API: Swap Face (Video)

- **FaceFusion**: New local nodes
  - FF: Advanced Swap Face (Image)
  - FF: Advanced Swap Face (Video)
  - FF: Face Detector
  - FF: Face Swap Applier
  - FF: Pixel Boost
  - FF: Visualize Faces

## First Time Setup

1. **Models will auto-download** when you first use face detection:
   - `scrfd_2.5g.onnx` (~10MB) - Face detection
   - `arcface_w600k_r50.onnx` (~166MB) - Face recognition
   - Stored in: `facefusion-comfyui/models/`

2. **GPU Acceleration**: Automatically uses CUDA if available

3. **API Token**: 
   - Still use '0' for free tier
   - Your actual token for paid tier

## Common Parameters Explained

### face_selector_mode
- `one`: Pick one face
- `many`: All faces
- `reference`: Match to reference image

### face_position
- 0 = first face (after sorting)
- 1 = second face
- 2 = third face, etc.

### sort_order
- `large-small`: Biggest face first (DEFAULT)
- `left-right`: Leftmost first
- `best-worst`: Highest confidence first
- etc.

### score_threshold
- 0.5 = default (balanced)
- Lower (0.3-0.4): Detect more faces, may include false positives
- Higher (0.6-0.8): Only very confident detections

### reference_face_distance
- 0.4-0.5: Very strict matching (same person)
- 0.5-0.6: Moderate matching (similar features)
- 0.6-0.8: Loose matching (broader similarity)

## Tips & Tricks

### Getting Best Results

1. **For group photos**: Use `large-small` sort, then visualize to see face order
2. **For profile faces**: Lower `score_threshold` to 0.4
3. **For reference matching**: 
   - Use clear, front-facing reference image
   - Start with distance 0.6, adjust if needed
4. **For videos**: Keep `max_workers` around 16 for balanced speed/memory

### Troubleshooting

**"No faces detected"**
- Lower `score_threshold`
- Ensure faces are visible and not too small
- Try different angles if available

**"Wrong face swapped"**
- Use `FF: Visualize Faces` to see face numbers
- Adjust `sort_order` or use `face_position`
- Try `reference` mode for specific person

**"Models downloading slowly"**
- First time only, ~176MB total
- Check internet connection
- Models cached after first download

## What's Different from Original?

| Feature | Before | Now |
|---------|--------|-----|
| Source images | Single only | Supports batches |
| Face selection | Automatic | Manual control available |
| Face detection | API only | Local ONNX models |
| Debug tools | None | Visualizer included |
| Reference matching | No | Yes, with adjustable threshold |
| Total nodes | 2 | 8 |

## File Structure

```
facefusion-comfyui/
├── facefusion_api/
│   ├── __init__.py          # Node registrations
│   ├── core.py              # 8 node implementations
│   ├── types.py             # Type definitions
│   ├── utils.py             # Utility functions
│   └── face_detector.py     # Face detection logic
├── models/                   # Auto-downloaded models
│   ├── scrfd_2.5g.onnx
│   └── arcface_w600k_r50.onnx
├── requirements.txt          # Dependencies
├── README.md                 # Full documentation
└── QUICK_START.md           # This file
```

## Next Steps

1. **Restart ComfyUI** if it's currently running
2. **Try the basic workflow first** to ensure API still works
3. **Experiment with Face Detector** on a group photo
4. **Test reference matching** with a known face
5. **Check out advanced nodes** for complex use cases

## Need Help?

- Check `README.md` for detailed documentation
- Use `FF: Visualize Faces` to debug face detection
- Start with simple workflows, then build complexity
- All API-based nodes work exactly as before (just with batch support)

## Future Enhancements

Ready to implement:
- Full local face swapping (no API needed)
- Complete pixel boost implementation
- Face filtering by age/gender/race
- Custom model support
- Advanced face alignment options

---

**Happy Face Swapping! 🎭**

