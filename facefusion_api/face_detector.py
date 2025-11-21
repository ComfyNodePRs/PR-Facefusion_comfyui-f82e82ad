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
                return []
        
        try:
            # Prepare input
            input_image, scale = self._prepare_detection_input(image)
            
            # Run detection
            outputs = self.detector_session.run(None, {self.detector_session.get_inputs()[0].name: input_image})
            
            # Parse results
            faces = self._parse_detection_output(outputs, scale, score_threshold)
            
            # Get embeddings for each face
            for face in faces:
                embedding = self._get_face_embedding(image, face)
                if embedding is not None:
                    face['embedding'] = embedding
            
            return faces
        except Exception as e:
            print(f"Error detecting faces: {e}")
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
        
        # SCRFD model outputs: [bboxes, kpss (landmarks), scores]
        if len(outputs) >= 3:
            bboxes = outputs[0]
            landmarks = outputs[1]
            scores = outputs[2]
            
            for i in range(bboxes.shape[1]):
                score = scores[0, i]
                if score < score_threshold:
                    continue
                
                # Get bounding box
                bbox = bboxes[0, i] / scale
                
                # Get landmarks (5 points)
                kps = landmarks[0, i].reshape(-1, 2) / scale
                
                face = create_face_dict(bbox, kps, float(score))
                faces.append(face)
        
        return faces
    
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

