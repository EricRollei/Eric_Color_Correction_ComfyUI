"""
color_cast_remover.py
Removes color casts and corrects white balance using multiple algorithms.
Outputs the corrected image plus the correction matrix for batch/video use.
"""

import torch
from typing import Optional, Tuple
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from color_utils import (
    gray_world_correction,
    white_patch_correction,
    skin_guided_wb_correction,
    apply_wb_scales,
    ensure_batch,
    ensure_mask_batch,
    prepare_mask,
    resize_mask_to_image,
)


WB_METHODS = ["gray_world", "white_patch", "skin_guided"]


class ColorCastRemover:
    """
    Removes color casts and corrects white balance.

    Methods:
      gray_world    - Assumes scene average should be neutral gray. Good general purpose.
      white_patch   - Assumes brightest region should be white. Good for scenes with white objects.
      skin_guided   - Uses skin mask as a known reference. Most accurate for portraits.

    Outputs the correction matrix (RGB scale factors) so you can apply the
    identical correction to a video batch using ApplySavedCorrection.
    """

    CATEGORY = "Eric_/Color Correction"
    FUNCTION = "correct"
    RETURN_TYPES = ("IMAGE", "CONDITIONING")
    RETURN_NAMES = ("image", "correction_matrix")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "method": (WB_METHODS, {"default": "skin_guided"}),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "display": "slider"
                }),
                "white_patch_percentile": ("FLOAT", {
                    "default": 99.0, "min": 90.0, "max": 100.0, "step": 0.5,
                    "display": "slider"
                }),
            },
            "optional": {
                "skin_mask": ("MASK",),
            }
        }

    def correct(self,
                image: torch.Tensor,
                method: str,
                strength: float,
                white_patch_percentile: float,
                skin_mask: Optional[torch.Tensor] = None):

        image_b, was_unbatched = ensure_batch(image)
        B = image_b.shape[0]

        mask_b = None
        if skin_mask is not None:
            mask_b = ensure_mask_batch(skin_mask, B)
            mask_b = resize_mask_to_image(mask_b, image_b)
            
        # Compute correction from first frame (or full batch mean for gray world)
        reference_frame = image_b[0]
        reference_mask = mask_b[0] if mask_b is not None else None

        if method == "gray_world":
            scales = gray_world_correction(reference_frame, mask=reference_mask)
        elif method == "white_patch":
            scales = white_patch_correction(
                reference_frame,
                percentile=white_patch_percentile,
                mask=reference_mask
            )
        elif method == "skin_guided":
            if reference_mask is None:
                # Fall back to gray world if no skin mask provided
                print("[ColorCastRemover] skin_guided requires a skin_mask. "
                      "Falling back to gray_world.")
                scales = gray_world_correction(reference_frame)
            else:
                scales = skin_guided_wb_correction(reference_frame, reference_mask)
        else:
            scales = torch.ones(3, device=image_b.device)

        # Apply to all frames in batch
        corrected = apply_wb_scales(image_b, scales, strength=strength)

        if was_unbatched:
            corrected = corrected.squeeze(0)

        # Package correction matrix as a passable dict
        # We use CONDITIONING type as a generic container for custom dicts
        # (common pattern in ComfyUI custom nodes for structured data passing)
        correction_matrix = [[{"wb_scales": scales.cpu().tolist(),
                                "method": method,
                                "strength": strength}, None]]

        return (corrected, correction_matrix)


NODE_CLASS_MAPPINGS = {
    "ColorCastRemover": ColorCastRemover,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ColorCastRemover": "Color Cast Remover (Eric_)",
}
