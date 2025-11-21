# Changelog

All notable changes to the FaceFusion ComfyUI project.

## [2.0.0] - 2025-11-21

### 🎉 Major Update - Enhanced Face Detection & Selection

### Added

#### New Nodes (6 total)
1. **FF: Advanced Swap Face (Image)** - Advanced face swapping with selection modes
2. **FF: Advanced Swap Face (Video)** - Advanced video face swapping with selection modes
3. **FF: Face Detector** - Local face detection with multiple selection modes
4. **FF: Face Swap Applier** - Apply swaps to specific detected faces
5. **FF: Visualize Faces** - Debug tool to visualize detected faces
6. **FF: Pixel Boost** - Face enhancement node (placeholder)

#### Features
- **Multiple Source Images Support**: All swap nodes now accept batches of source images
- **Local Face Detection**: ONNX-based face detection using InsightFace models
  - SCRFD for face detection
  - ArcFace for face recognition/embedding
- **Face Selection Modes**:
  - `one`: Select single face by position
  - `many`: Select all faces
  - `reference`: Match faces to reference image
- **Face Sorting Options**: 8 different sorting methods
  - large-small, small-large
  - left-right, right-left
  - top-bottom, bottom-top
  - best-worst, worst-best
- **Reference Face Matching**: Find faces similar to a reference with adjustable threshold
- **Auto Model Download**: Automatically downloads required ONNX models on first use
- **GPU Acceleration**: Automatic CUDA support when available
- **Face Visualization**: Debug tool with bounding boxes and landmarks

#### New Modules
- `facefusion_api/utils.py`: Utility functions for face processing
- `facefusion_api/face_detector.py`: Face detection and recognition implementation
- `facefusion_api/types.py`: Enhanced type definitions

#### Documentation
- `README.md`: Comprehensive documentation
- `QUICK_START.md`: Quick start guide with workflows
- `CHANGELOG.md`: This file

### Changed

#### Updated Nodes
- **FF API: Swap Face (Image)**: Now accepts multiple source images
- **FF API: Swap Face (Video)**: Now accepts multiple source images

#### Dependencies
- Added `opencv-python>=4.8.0` - Image processing
- Added `numpy>=1.24.0` - Numerical operations
- Added `onnxruntime>=1.16.0` - Model inference
- Added `requests>=2.31.0` - Model downloading
- Added `tqdm>=4.66.0` - Progress bars

### Technical Details

#### Architecture
- Modular design with separate utilities and detection modules
- Type-safe with comprehensive type hints
- Error handling with graceful fallbacks
- Efficient face caching and batching

#### Models
- Detection Model: SCRFD 2.5G (~10MB)
  - Input: 640x640
  - Detection threshold: 0.5 (configurable)
- Recognition Model: ArcFace W600K-R50 (~166MB)
  - Input: 112x112
  - Embedding: 512-dimensional

#### Performance
- GPU acceleration via CUDA when available
- CPU fallback for compatibility
- Model caching for fast subsequent runs
- Parallel video processing with configurable workers

### Face Selection Algorithm
```
1. Detect all faces in target image
2. Extract embeddings for each face
3. Apply selection mode:
   - one: Sort faces, pick by position
   - many: Return all faces
   - reference: Compare embeddings, filter by distance
4. Return selected faces for swapping
```

### Distance Calculation
- Uses cosine similarity between embeddings
- Normalized to 0-1 range
- Lower values = more similar faces

## [1.0.0] - Initial Release

### Added
- Basic face swapping for images via FaceFusion API
- Basic face swapping for videos via FaceFusion API
- API token support
- Model selection (hyperswap 1a/1b/1c)
- Multi-threaded video processing

---

## Upgrade Guide

### From 1.0.0 to 2.0.0

**No Breaking Changes!** Your existing workflows will continue to work.

#### What Works Automatically
- All your existing workflows using `SwapFaceImage` and `SwapFaceVideo`
- API tokens and settings
- Model selections

#### What's Enhanced
- `source_image` inputs now accept batches
- More control with new advanced nodes
- Local face detection available

#### New Capabilities
1. **Face Selection**: Use advanced nodes to select specific faces
2. **Debug Visualization**: Use Face Detector + Visualizer to see what's detected
3. **Reference Matching**: Match faces to specific people
4. **Local Detection**: No API calls needed for face detection

#### Migration Path
1. **Keep using basic nodes** if you're happy with current workflow
2. **Try visualizer** to understand face detection in your images
3. **Upgrade to advanced nodes** when you need specific face control
4. **Build complex workflows** with detector + applier for maximum control

---

## Future Roadmap

### Planned Features
- [ ] Full local face swapping (no API)
- [ ] Complete pixel boost implementation
- [ ] Face filtering (age/gender/race)
- [ ] Multiple face swappers in one workflow
- [ ] Custom model support
- [ ] Video frame interpolation
- [ ] Batch processing utilities
- [ ] Face morphing
- [ ] Expression transfer

### Under Consideration
- [ ] Real-time preview
- [ ] Style transfer
- [ ] Face beautification
- [ ] Automatic face tracking
- [ ] 3D face reconstruction
- [ ] Custom training support

---

## Support & Contributions

### Reporting Issues
- Check existing issues first
- Provide workflow JSON if possible
- Include error messages and logs
- Specify ComfyUI version

### Feature Requests
- Describe use case
- Explain expected behavior
- Suggest implementation if possible

### Contributing
- Fork the repository
- Create feature branch
- Test thoroughly
- Submit pull request

---

## Credits

### Models & Algorithms
- **InsightFace**: SCRFD and ArcFace models
- **FaceFusion**: API and inspiration

### Dependencies
- **ComfyUI**: Node-based interface
- **ONNX Runtime**: Model inference
- **OpenCV**: Image processing
- **PyTorch**: Tensor operations

---

**Version Format**: [Major.Minor.Patch]
- **Major**: Breaking changes or major features
- **Minor**: New features, backward compatible
- **Patch**: Bug fixes and small improvements

