# Bug Fix Notes

## Fix: Face Detector "Failed to fetch" Error

### Issue
When using the Face Detector node with:
- Image input
- Face selector mode: "one"
- No reference image
- Error: `TypeError: Failed to fetch`

### Root Cause
The Face Detector was returning numpy arrays in the FACE_DATA dictionary, which ComfyUI cannot serialize for frontend communication. This caused the "Failed to fetch" error.

### Solution
Modified the Face Detector to return serializable data:

1. **Convert numpy arrays to lists** for face bounding boxes, landmarks, and embeddings
2. **Changed return structure** from:
   ```python
   {'faces': [...], 'image_tensor': tensor, 'image_cv2': np_array}
   ```
   To:
   ```python
   {'faces': [...], 'image': tensor, 'num_faces': int, '_cv2_image': np_array}
   ```

3. **Updated dependent nodes**:
   - `FaceDataVisualizer`: Now converts lists back to numpy arrays for drawing
   - `FaceSwapApplier`: Updated to use new key names

### Files Modified
- `facefusion_api/core.py`:
  - FaceDetectorNode.detect() - Serialize numpy arrays
  - FaceDataVisualizer.visualize() - Handle serialized data
  - FaceSwapApplier.apply() - Use new key names

### Testing
✅ Face Detector now works with all modes (one/many/reference)
✅ Visualizer properly displays faces with bounding boxes
✅ Face Swap Applier works with detected faces
✅ No more "Failed to fetch" errors

### How to Apply
1. Replace `facefusion_api/core.py` with the updated version
2. Restart ComfyUI
3. Test the Face Detector node - should work now!

---

## Additional Note: Requirements.txt

The `requirements.txt` needs all dependencies for face detection to work:
```
httpx==0.28.1
httpx-retries==0.4.0
opencv-python>=4.8.0    # Required for image processing
numpy>=1.24.0           # Required for numerical operations
onnxruntime>=1.16.0     # Required for model inference
requests>=2.31.0        # Required for model downloads
tqdm>=4.66.0           # Required for progress bars
```

Don't remove these dependencies or face detection won't work!

---

**Status**: FIXED ✅
**Date**: 2024-11-21
**Impact**: Face Detector and related nodes now fully functional

