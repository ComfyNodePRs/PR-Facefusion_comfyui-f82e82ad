"""
Local face detection and analysis using ONNX models.
This module provides face detection without relying on external APIs.
"""
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from .utils import (
    VisionFrame, BoundingBox, FaceLandmark5, Face,
    create_face_dict, sort_faces_by_order, select_face_by_position,
    find_matching_faces, get_model_path, ensure_model_exists
)


class FaceDetector:
    """Face detector using ONNX models."""
    
    # Model download URLs (using InsightFace models)
    MODEL_URLS = {
        'scrfd_2.5g': 'https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/scrfd_2.5g.onnx',
        'arcface_w600k_r50': 'https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/arcface_w600k_r50.onnx',
    }
    
    def __init__(self, detector_model: str = 'scrfd_2.5g', recognition_model: str = 'arcface_w600k_r50'):
        self.detector_model_name = detector_model
        self.recognition_model_name = recognition_model
        self.detector_session = None
        self.recognition_session = None
        self.detector_input_size = (640, 640)
        self.recognition_input_size = (112, 112)
        
    def initialize(self) -> bool:
        """Initialize the detector and recognition models."""
        try:
            # Ensure models exist
            detector_path = get_model_path(f'{self.detector_model_name}.onnx')
            recognition_path = get_model_path(f'{self.recognition_model_name}.onnx')
            
            # Download if needed
            if not os.path.exists(detector_path):
                print(f"Downloading face detector model: {self.detector_model_name}")
                if not ensure_model_exists(
                    f'{self.detector_model_name}.onnx',
                    self.MODEL_URLS.get(self.detector_model_name)
                ):
                    print(f"Failed to download detector model")
                    return False
            
            if not os.path.exists(recognition_path):
                print(f"Downloading face recognition model: {self.recognition_model_name}")
                if not ensure_model_exists(
                    f'{self.recognition_model_name}.onnx',
                    self.MODEL_URLS.get(self.recognition_model_name)
                ):
                    print(f"Failed to download recognition model")
                    return False
            
            # Initialize ONNX sessions
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.detector_session = ort.InferenceSession(detector_path, providers=providers)
            self.recognition_session = ort.InferenceSession(recognition_path, providers=providers)
            
            print(f"Face detector initialized successfully")
            return True
        except Exception as e:
            print(f"Error initializing face detector: {e}")
            return False
    
    def detect_faces(
        self,
        image: VisionFrame,
        score_threshold: float = 0.5
    ) -> List[Face]:
        """Detect faces in an image."""
        if self.detector_session is None:
            if not self.initialize():
                print("Failed to initialize detector")
                return []
        
        try:
            print(f"Detecting faces with threshold {score_threshold}")
            print(f"Input image shape: {image.shape}")
            
            # Prepare input
            input_image, scale = self._prepare_detection_input(image)
            print(f"Prepared input shape: {input_image.shape}, scale: {scale}")
            
            # Run detection
            outputs = self.detector_session.run(None, {self.detector_session.get_inputs()[0].name: input_image})
            print(f"Got {len(outputs)} outputs from detector")
            for i, out in enumerate(outputs):
                print(f"  Output {i} shape: {out.shape}")
            
            # Parse results
            faces = self._parse_detection_output(outputs, scale, score_threshold)
            print(f"Parsed {len(faces)} faces")
            
            # Get embeddings for each face
            for face in faces:
                embedding = self._get_face_embedding(image, face)
                if embedding is not None:
                    face['embedding'] = embedding
            
            print(f"Returning {len(faces)} faces with embeddings")
            return faces
        except Exception as e:
            print(f"Error detecting faces: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def _prepare_detection_input(self, image: VisionFrame) -> Tuple[NDArray, float]:
        """Prepare image for detection model."""
        h, w = image.shape[:2]
        target_h, target_w = self.detector_input_size
        
        # Calculate scale
        scale = min(target_h / h, target_w / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h))
        
        # Create padded image
        padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        
        # Normalize and transpose
        input_image = padded.astype(np.float32)
        input_image = (input_image - 127.5) / 128.0
        input_image = np.transpose(input_image, (2, 0, 1))
        input_image = np.expand_dims(input_image, 0)
        
        return input_image, scale
    
    def _parse_detection_output(
        self,
        outputs: List[NDArray],
        scale: float,
        score_threshold: float
    ) -> List[Face]:
        """Parse detection model output."""
        faces = []
        
        try:
            # SCRFD outputs are complex with multiple stride levels
            # We need to decode them properly
            fmc = 3  # number of stride levels
            feat_stride_fpn = [8, 16, 32]
            num_anchors = 2
            
            center_cache = {}
            scores_list = []
            bboxes_list = []
            kpss_list = []
            
            input_height, input_width = self.detector_input_size
            
            for idx, stride in enumerate(feat_stride_fpn):
                # Get scores
                scores = outputs[idx]
                bbox_preds = outputs[idx + fmc]
                kps_preds = outputs[idx + fmc * 2] if len(outputs) > idx + fmc * 2 else None
                
                height = input_height // stride
                width = input_width // stride
                key = (height, width, stride)
                
                if key in center_cache:
                    anchor_centers = center_cache[key]
                else:
                    anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                    anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                    
                    if num_anchors > 1:
                        anchor_centers = np.stack([anchor_centers] * num_anchors, axis=1).reshape((-1, 2))
                    center_cache[key] = anchor_centers
                
                # Reshape predictions
                scores = scores.reshape((-1, 1))
                bbox_preds = bbox_preds.reshape((-1, 4))
                
                # Decode bboxes
                pos_inds = np.where(scores >= score_threshold)[0]
                bboxes = self._distance2bbox(anchor_centers, bbox_preds)
                bboxes = bboxes[pos_inds]
                scores = scores[pos_inds]
                
                # Decode keypoints if available
                kpss = None
                if kps_preds is not None:
                    kps_preds = kps_preds.reshape((-1, 10))
                    kpss = self._distance2kps(anchor_centers, kps_preds)
                    kpss = kpss[pos_inds]
                
                scores_list.append(scores)
                bboxes_list.append(bboxes)
                if kpss is not None:
                    kpss_list.append(kpss)
            
            # Concatenate all levels
            if len(scores_list) > 0:
                scores_all = np.vstack(scores_list)
                bboxes_all = np.vstack(bboxes_list)
                kpss_all = np.vstack(kpss_list) if len(kpss_list) > 0 else None
                
                # Apply NMS
                keep_indices = self._nms(bboxes_all, scores_all.flatten(), 0.4)
                
                for idx in keep_indices:
                    bbox = bboxes_all[idx] / scale
                    score = float(scores_all[idx])
                    kps = kpss_all[idx].reshape(-1, 2) / scale if kpss_all is not None else np.zeros((5, 2))
                    
                    face = create_face_dict(bbox, kps, score)
                    faces.append(face)
        
        except Exception as e:
            print(f"Error parsing detection output: {e}")
            import traceback
            traceback.print_exc()
        
        return faces
    
    def _distance2bbox(self, points, distance):
        """Decode bounding boxes from center points and distances."""
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.stack([x1, y1, x2, y2], axis=-1)
    
    def _distance2kps(self, points, distance):
        """Decode keypoints from center points and distances."""
        preds = []
        for i in range(0, distance.shape[1], 2):
            px = points[:, 0] + distance[:, i]
            py = points[:, 1] + distance[:, i + 1]
            preds.append(px)
            preds.append(py)
        return np.stack(preds, axis=-1)
    
    def _nms(self, boxes, scores, threshold):
        """Non-maximum suppression."""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(ovr <= threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def _get_face_embedding(self, image: VisionFrame, face: Face) -> Optional[NDArray]:
        """Extract face embedding for recognition."""
        if self.recognition_session is None:
            return None
        
        try:
            # Align and crop face
            aligned_face = self._align_face(image, face['landmarks'])
            if aligned_face is None:
                return None
            
            # Prepare input
            input_face = cv2.resize(aligned_face, self.recognition_input_size)
            input_face = input_face.astype(np.float32)
            input_face = (input_face - 127.5) / 128.0
            input_face = np.transpose(input_face, (2, 0, 1))
            input_face = np.expand_dims(input_face, 0)
            
            # Run recognition
            outputs = self.recognition_session.run(
                None,
                {self.recognition_session.get_inputs()[0].name: input_face}
            )
            
            embedding = outputs[0].flatten()
            # Normalize embedding
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding
        except Exception as e:
            print(f"Error extracting face embedding: {e}")
            return None
    
    def _align_face(self, image: VisionFrame, landmarks: FaceLandmark5) -> Optional[VisionFrame]:
        """Align face using landmarks."""
        try:
            # Reference landmarks for alignment (ArcFace standard)
            reference_landmarks = np.array([
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041]
            ], dtype=np.float32)
            
            # Calculate transformation matrix
            matrix = cv2.estimateAffinePartial2D(
                landmarks,
                reference_landmarks,
                method=cv2.LMEDS
            )[0]
            
            if matrix is None:
                return None
            
            # Warp face
            aligned_face = cv2.warpAffine(
                image,
                matrix,
                self.recognition_input_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0)
            )
            
            return aligned_face
        except Exception as e:
            print(f"Error aligning face: {e}")
            return None


# Global detector instance
_detector_instance = None


def get_face_detector() -> FaceDetector:
    """Get global face detector instance."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = FaceDetector()
    return _detector_instance


def detect_faces(
    image: VisionFrame,
    score_threshold: float = 0.5,
    sort_order: str = 'large-small'
) -> List[Face]:
    """Detect and sort faces in an image."""
    detector = get_face_detector()
    faces = detector.detect_faces(image, score_threshold)
    return sort_faces_by_order(faces, sort_order)


def select_faces(
    target_image: VisionFrame,
    mode: str = 'one',
    position: int = 0,
    reference_face: Optional[Face] = None,
    distance_threshold: float = 0.6,
    score_threshold: float = 0.5
) -> List[Face]:
    """
    Select faces from target image based on mode.
    
    Args:
        target_image: Target image to detect faces in
        mode: Selection mode - 'one', 'many', or 'reference'
        position: Face position for 'one' mode (0-indexed)
        reference_face: Reference face for 'reference' mode
        distance_threshold: Maximum distance for face matching
        score_threshold: Minimum detection score
    
    Returns:
        List of selected faces
    """
    # Detect all faces
    target_faces = detect_faces(target_image, score_threshold)
    
    if mode == 'many':
        return target_faces
    
    if mode == 'one':
        selected = select_face_by_position(target_faces, position)
        return [selected] if selected else []
    
    if mode == 'reference' and reference_face:
        return find_matching_faces(reference_face, target_faces, distance_threshold)
    
    return []

