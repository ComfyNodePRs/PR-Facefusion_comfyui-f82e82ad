# FaceFusion ComfyUI Nodes

Advanced face swapping nodes for ComfyUI with local face detection, selection, and enhancement capabilities.

## Features

- **Multiple Source Images Support**: All swap nodes now accept multiple source images (batch support)
- **Advanced Face Selection**: Select specific faces using various modes
- **Local Face Detection**: Built-in face detection without external API dependencies
- **Face Matching**: Match faces based on reference images with adjustable distance thresholds
- **Pixel Boost**: Enhanced face quality (integrated with API)
- **Face Visualization**: Debug tool to visualize detected faces
- **Auto Model Download**: Automatically downloads required ONNX models on first use

## Installation

1. Clone this repository into your ComfyUI custom_nodes folder:
```bash
cd ComfyUI/custom_nodes
git clone <your-repo-url> facefusion-comfyui
```

2. Activate your ComfyUI virtual environment and install dependencies:
```bash
# Windows
.venv\Scripts\activate
pip install -r requirements.txt

# Linux/Mac
source .venv/bin/activate
pip install -r requirements.txt
```

3. Restart ComfyUI

## Available Nodes

### Basic API Nodes

#### FF API: Swap Face (Image)
Basic face swapping for images using FaceFusion API.
- **Inputs**: 
  - `source_images`: Source face(s) - supports multiple images
  - `target_image`: Target image
  - `api_token`: API token (use '0' for free tier)
  - `face_swapper_model`: Model selection (hyperswap_1a/1b/1c_256)
- **Output**: Swapped image

#### FF API: Swap Face (Video)
Basic face swapping for videos using FaceFusion API.
- **Inputs**: Same as image version plus:
  - `target_video`: Target video
  - `max_workers`: Number of parallel workers (1-32, default: 16)
- **Output**: Swapped video

### Advanced Nodes

#### FF: Advanced Swap Face (Image)
Advanced face swapping with face selection options.
- **Additional Inputs**:
  - `face_selector_mode`: Selection mode
    - `one`: Select single face by position
    - `many`: Select all faces
    - `reference`: Match faces to reference image
  - `face_position`: Face index for 'one' mode (0-based)
  - `score_threshold`: Minimum detection confidence (0.0-1.0)
  - `reference_image`: (Optional) Reference image for 'reference' mode
  - `reference_face_distance`: (Optional) Max distance for face matching (0.0-1.0)

#### FF: Advanced Swap Face (Video)
Advanced video face swapping with face selection options.
- Same inputs as Advanced Image version plus video-specific options

### Face Detection & Utility Nodes

#### FF: Face Detector
Detects and selects faces from an image with various options.
- **Inputs**:
  - `image`: Input image
  - `face_selector_mode`: Selection mode (one/many/reference)
  - `face_position`: Face index for 'one' mode
  - `sort_order`: Face sorting (large-small, left-right, etc.)
  - `score_threshold`: Minimum detection confidence
  - `reference_image`: (Optional) Reference for matching
  - `reference_face_distance`: (Optional) Matching threshold
- **Output**: `FACE_DATA` - Contains detected faces and metadata

#### FF: Face Swap Applier
Apply face swap to specific detected faces.
- **Inputs**:
  - `source_images`: Source face(s)
  - `target_face_data`: Face data from Face Detector
  - `api_token`: API token
  - `face_swapper_model`: Model selection
  - `face_index`: Which detected face to swap (0-based)
- **Outputs**: Swapped image and face data

#### FF: Visualize Faces
Debug tool to visualize detected faces.
- **Inputs**:
  - `face_data`: Face data from Face Detector
  - `draw_landmarks`: Show facial landmarks (boolean)
  - `draw_bbox`: Show bounding boxes (boolean)
- **Output**: Visualization image with face annotations

#### FF: Pixel Boost
Enhance face quality with pixel boost.
- **Inputs**:
  - `image`: Input image
  - `pixel_boost`: Enhancement level (1x/2x/4x)
- **Output**: Enhanced image

## Usage Examples

### Example 1: Basic Face Swap
```
Load Image (source) -> FF API: Swap Face (Image) <- Load Image (target)
                              ↓
                        Preview Image
```

### Example 2: Multiple Source Images
```
Load Image Batch (sources) -> FF API: Swap Face (Image) <- Load Image (target)
                                      ↓
                              Preview Image
```
*Note: When using multiple source images, the node will use the first image or average the embeddings*

### Example 3: Advanced Face Selection with Reference
```
Load Image (source) ----→ FF: Advanced Swap Face (Image) <- Load Image (target)
Load Image (reference) ↗         ↓
                          Preview Image
```
Set `face_selector_mode` to "reference" and adjust `reference_face_distance` to control matching strictness.

### Example 4: Detailed Face Detection Workflow
```
Load Image (target) -> FF: Face Detector -> FF: Visualize Faces
                            ↓                        ↓
                       FACE_DATA              Preview (debug)
                            ↓
Load Image (source) -> FF: Face Swap Applier
                            ↓
                     Preview Image (result)
```

### Example 5: Video with Face Selection
```
Load Image Batch (sources) -> FF: Advanced Swap Face (Video) <- Load Video (target)
Load Image (reference) ----↗           ↓
                                  Save Video
```

## Face Selector Modes

### One Mode
Selects a single face based on position after sorting.
- Set `face_position` to choose which face (0 = first, 1 = second, etc.)
- Use `sort_order` to control which face is "first" (e.g., largest, leftmost)

### Many Mode
Selects all detected faces in the image.
- Useful when you want to swap all faces
- Respects sorting order

### Reference Mode
Matches faces based on similarity to a reference face.
- Provide a `reference_image` containing the target person's face
- Adjust `reference_face_distance` (lower = stricter matching)
  - 0.4-0.5: Very strict (same person only)
  - 0.5-0.6: Moderate (similar faces)
  - 0.6-0.8: Loose (broader matching)

## Sort Orders

- `large-small`: Biggest face first (default)
- `small-large`: Smallest face first
- `left-right`: Leftmost face first
- `right-left`: Rightmost face first
- `top-bottom`: Topmost face first
- `bottom-top`: Bottommost face first
- `best-worst`: Highest confidence first
- `worst-best`: Lowest confidence first

## Model Downloads

Face detection models are automatically downloaded on first use:
- `scrfd_2.5g.onnx`: Face detection model (~10MB)
- `arcface_w600k_r50.onnx`: Face recognition model (~166MB)

Models are stored in the `models/` directory within this custom node folder.

## API Token

To use the FaceFusion API nodes:
1. Get a free token from https://facefusion.io
2. For free tier, use '0' as the token
3. For paid tiers, use your actual API token

## Performance Tips

1. **For Videos**: Adjust `max_workers` based on your system
   - More workers = faster processing but more memory usage
   - Recommended: 8-16 for most systems

2. **Face Detection**: 
   - Lower `score_threshold` to detect more faces (but may include false positives)
   - Higher threshold for more confident detections only

3. **Memory**: Face detection models load once and stay in memory
   - First run will be slower (model download + loading)
   - Subsequent runs are much faster

## Troubleshooting

### No faces detected
- Lower the `score_threshold`
- Ensure faces are clearly visible and front-facing
- Check image quality and resolution

### Wrong face selected
- Use `FF: Visualize Faces` to see all detected faces
- Adjust `sort_order` or `face_position`
- Try `reference` mode with a clear reference image

### Models not downloading
- Check internet connection
- Ensure `models/` directory has write permissions
- Manually download models and place in `models/` directory

### API errors
- Verify API token is correct
- Check FaceFusion API status
- Ensure images are not too large (resize if needed)

## Technical Details

### Face Detection
Uses InsightFace's SCRFD for detection and ArcFace for recognition:
- Detection: SCRFD 2.5G model (640x640 input)
- Recognition: ArcFace W600K-R50 (112x112 input)
- Hardware: Automatic GPU acceleration if available (CUDA), falls back to CPU

### Face Matching Algorithm
- Extracts 512-dimensional face embeddings
- Calculates cosine distance between embeddings
- Normalizes distance to 0-1 range
- Matches if distance < threshold

## Future Enhancements

Planned features:
- Local face swapping (no API required)
- Full pixel boost implementation
- Face enhancement options
- Age/gender/race filtering
- Custom model support

## Credits

- FaceFusion API: https://facefusion.io
- InsightFace: Face detection and recognition models
- ComfyUI: Node-based interface

## License

See LICENSE.md for details.
