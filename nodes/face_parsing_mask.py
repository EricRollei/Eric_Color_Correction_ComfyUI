"""
face_parsing_mask.py
Generates a highly accurate skin mask using a lightweight Segformer face parsing model.
It explicitly selects skin, nose, and neck, while ignoring lips, eyes, hair, and background.
"""

import torch
import numpy as np
import cv2
from typing import Tuple
import folder_paths
import os

class FaceParsingSkinMask:
    """
    Generates a high-quality skin mask using a HuggingFace Segformer model.
    Downloads the model automatically on first run (approx 339MB).
    Explicitly includes skin, nose, and neck.
    Explicitly excludes lips, eyes, eyebrows, hair, and background.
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
                "include_neck": ("BOOLEAN", {"default": True}),
                "include_ears": ("BOOLEAN", {"default": True}),
                "feathering": ("INT", {"default": 5, "min": 0, "max": 32, "step": 1}),
            }
        }

    def __init__(self):
        self.processor = None
        self.model = None

    def load_model(self):
        if self.processor is None or self.model is None:
            try:
                from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
            except ImportError:
                raise ImportError("Please install transformers: pip install transformers")
            
            model_id = "jonathandinu/face-parsing"
            print(f"[Eric_ColorCorrection] Loading Face Parsing Model ({model_id})...")
            self.processor = SegformerImageProcessor.from_pretrained(model_id)
            self.model = SegformerForSemanticSegmentation.from_pretrained(model_id)
            
            # Move to GPU if available
            if torch.cuda.is_available():
                self.model = self.model.to("cuda")

    def generate_mask(self, image: torch.Tensor, include_neck: bool, include_ears: bool, feathering: int) -> Tuple[torch.Tensor]:
        self.load_model()
        
        # ComfyUI images are [B, H, W, C] in RGB format, float32 [0, 1]
        B, H, W, C = image.shape
        masks = []
        
        # Labels for jonathandinu/face-parsing:
        # 0: 'background', 1: 'skin', 2: 'nose', 3: 'eye_g', 4: 'l_eye', 5: 'r_eye', 
        # 6: 'l_brow', 7: 'r_brow', 8: 'l_ear', 9: 'r_ear', 10: 'mouth', 11: 'u_lip', 
        # 12: 'l_lip', 13: 'hair', 14: 'hat', 15: 'ear_r', 16: 'neck_l', 17: 'neck', 18: 'cloth'
        
        target_labels = [1, 2] # Skin, Nose
        if include_neck:
            target_labels.append(17) # neck
        if include_ears:
            target_labels.extend([8, 9]) # l_ear, r_ear
            
        device = self.model.device
            
        for i in range(B):
            # Convert to format expected by processor (H, W, C) uint8 numpy array
            img_np = (image[i].cpu().numpy() * 255).astype(np.uint8)
            
            # Process image
            inputs = self.processor(images=img_np, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                
            # Resize logits to original image size
            logits = outputs.logits
            upsampled_logits = torch.nn.functional.interpolate(
                logits,
                size=(H, W),
                mode="bilinear",
                align_corners=False
            )
            
            # Get predicted class for each pixel
            pred_labels = upsampled_logits.argmax(dim=1)[0].cpu().numpy()
            
            # Create binary mask for target labels
            base_mask = np.isin(pred_labels, target_labels).astype(np.uint8) * 255
            
            # Apply feathering
            if feathering > 0:
                ksize = feathering * 2 + 1
                base_mask = cv2.GaussianBlur(base_mask, (ksize, ksize), 0)
            
            # Convert back to torch tensor [H, W] float32 [0, 1]
            mask_tensor = torch.from_numpy(base_mask).float() / 255.0
            masks.append(mask_tensor)
            
        # Stack into [B, H, W]
        final_mask = torch.stack(masks, dim=0)
        
        return (final_mask,)

NODE_CLASS_MAPPINGS = {
    "FaceParsingSkinMask": FaceParsingSkinMask,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FaceParsingSkinMask": "Face Parsing Skin Mask (Eric_)",
}
