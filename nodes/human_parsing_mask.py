import torch
import numpy as np
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
import torch.nn.functional as F

class HumanParsingSkinMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "include_face": ("BOOLEAN", {"default": True}),
                "include_arms": ("BOOLEAN", {"default": True}),
                "include_legs": ("BOOLEAN", {"default": True}),
                "confidence_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "generate_mask"
    CATEGORY = "Eric_Color_Correction/Masking"

    def __init__(self):
        self.model_name = "mattmdjaga/segformer_b2_clothes"
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Labels from the model:
        # 11: 'Face', 12: 'Left-leg', 13: 'Right-leg', 14: 'Left-arm', 15: 'Right-arm'
        self.face_labels = [11]
        self.arm_labels = [14, 15]
        self.leg_labels = [12, 13]

    def load_model(self):
        if self.model is None:
            self.processor = SegformerImageProcessor.from_pretrained(self.model_name)
            self.model = SegformerForSemanticSegmentation.from_pretrained(self.model_name).to(self.device)

    def generate_mask(self, image, include_face=True, include_arms=True, include_legs=True, confidence_threshold=0.5):
        self.load_model()
        
        # ComfyUI images are (B, H, W, C) in [0, 1]
        # Segformer expects (B, C, H, W) in [0, 255] or normalized by processor
        
        batch_size, h, w, c = image.shape
        masks = []
        
        target_labels = []
        if include_face:
            target_labels.extend(self.face_labels)
        if include_arms:
            target_labels.extend(self.arm_labels)
        if include_legs:
            target_labels.extend(self.leg_labels)
            
        if not target_labels:
            # Return empty mask if nothing selected
            return (torch.zeros((batch_size, h, w), dtype=torch.float32),)

        for i in range(batch_size):
            # Convert to numpy array in [0, 255] for the processor
            img_np = (image[i].cpu().numpy() * 255).astype(np.uint8)
            
            # Process image
            inputs = self.processor(images=img_np, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                
            # Get logits and resize to original image size
            logits = outputs.logits  # (1, num_classes, H/4, W/4)
            upsampled_logits = F.interpolate(
                logits,
                size=(h, w),
                mode="bilinear",
                align_corners=False
            )
            
            # Apply softmax to get probabilities
            probs = F.softmax(upsampled_logits, dim=1)[0]  # (num_classes, H, W)
            
            # Sum probabilities for all target labels
            skin_prob = torch.zeros((h, w), device=self.device)
            for label_idx in target_labels:
                skin_prob += probs[label_idx]
                
            # Apply threshold
            mask = (skin_prob > confidence_threshold).float()
            masks.append(mask.cpu())
            
        # Stack masks back into batch
        final_mask = torch.stack(masks)
        
        return (final_mask,)
