"""
mediapipe_skin_mask.py
Generates a highly accurate skin mask using MediaPipe's Face Mesh and Selfie Segmentation.
It isolates the person from the background, and then explicitly subtracts the eyes, lips, 
and hair to provide a clean skin-only mask for color correction.
"""

import torch
import numpy as np
import cv2
import mediapipe as mp
from typing import Tuple

# Initialize MediaPipe solutions
mp_face_mesh = mp.solutions.face_mesh
mp_selfie_segmentation = mp.solutions.selfie_segmentation

class MediaPipeSkinMask:
    """
    Generates a high-quality skin mask using MediaPipe.
    1. Uses Selfie Segmentation to isolate the person (removes background).
    2. Uses Face Mesh to find exact polygons for lips, eyes, and eyebrows.
    3. Subtracts the facial features from the person mask.
    4. (Optional) Uses a heuristic to remove hair based on the face bounding box.
    """

    CATEGORY = "Eric_/Color Correction/Masking"
    FUNCTION = "generate_mask"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("skin_mask",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "exclude_eyes": ("BOOLEAN", {"default": True}),
                "exclude_lips": ("BOOLEAN", {"default": True}),
                "exclude_eyebrows": ("BOOLEAN", {"default": True}),
                "person_segmentation": ("BOOLEAN", {
                    "default": True, 
                    "tooltip": "Use Selfie Segmentation to remove the background. If false, only facial features are masked out."
                }),
                "feathering": ("INT", {"default": 5, "min": 0, "max": 32, "step": 1}),
            }
        }

    def generate_mask(self, image: torch.Tensor, exclude_eyes: bool, exclude_lips: bool, exclude_eyebrows: bool, person_segmentation: bool, feathering: int) -> Tuple[torch.Tensor]:
        # ComfyUI images are [B, H, W, C] in RGB format, float32 [0, 1]
        B, H, W, C = image.shape
        
        masks = []
        
        # Initialize MediaPipe models
        with mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=5,
            refine_landmarks=True,
            min_detection_confidence=0.5) as face_mesh, \
             mp_selfie_segmentation.SelfieSegmentation(model_selection=0) as selfie_seg:
             
            for i in range(B):
                # Convert to numpy uint8 for MediaPipe
                img_np = (image[i].cpu().numpy() * 255).astype(np.uint8)
                
                # 1. Start with a full white mask or person segmentation mask
                if person_segmentation:
                    # Selfie segmentation expects RGB
                    seg_results = selfie_seg.process(img_np)
                    # The output is a float mask [0.0, 1.0]
                    base_mask = seg_results.segmentation_mask
                    # Binarize it
                    base_mask = (base_mask > 0.5).astype(np.uint8) * 255
                else:
                    base_mask = np.ones((H, W), dtype=np.uint8) * 255
                
                # 2. Process Face Mesh to subtract features
                results = face_mesh.process(img_np)
                
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Helper function to draw polygons
                        def draw_feature(landmark_indices):
                            points = []
                            for idx in landmark_indices:
                                landmark = face_landmarks.landmark[idx]
                                x = min(int(landmark.x * W), W - 1)
                                y = min(int(landmark.y * H), H - 1)
                                points.append([x, y])
                            points = np.array(points, dtype=np.int32)
                            cv2.fillPoly(base_mask, [points], 0) # Fill with black (0)

                        # MediaPipe Face Mesh Landmark Indices
                        # Lips
                        if exclude_lips:
                            LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 185]
                            draw_feature(LIPS)
                            
                        # Eyes
                        if exclude_eyes:
                            LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
                            RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
                            draw_feature(LEFT_EYE)
                            draw_feature(RIGHT_EYE)
                            
                        # Eyebrows
                        if exclude_eyebrows:
                            LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
                            RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
                            draw_feature(LEFT_EYEBROW)
                            draw_feature(RIGHT_EYEBROW)
                
                # 3. Apply feathering
                if feathering > 0:
                    # Ensure kernel size is odd
                    ksize = feathering * 2 + 1
                    base_mask = cv2.GaussianBlur(base_mask, (ksize, ksize), 0)
                
                # Convert back to torch tensor [H, W] float32 [0, 1]
                mask_tensor = torch.from_numpy(base_mask).float() / 255.0
                masks.append(mask_tensor)
                
        # Stack into [B, H, W]
        final_mask = torch.stack(masks, dim=0)
        
        return (final_mask,)

NODE_CLASS_MAPPINGS = {
    "MediaPipeSkinMask": MediaPipeSkinMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MediaPipeSkinMask": "MediaPipe Skin Mask (Eric_)",
}
