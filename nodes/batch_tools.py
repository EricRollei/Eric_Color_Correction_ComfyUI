"""
batch_tools.py
MaskBatchPropagate - tiles a single mask across a full image batch (for video).
ApplySavedCorrection - applies a locked correction matrix to an image batch.
"""

import torch
from typing import Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from color_utils import (
    apply_wb_scales,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
    rotate_chrominance,
    scale_chrominance,
    ensure_batch,
    ensure_mask_batch,
)


# ---------------------------------------------------------------------------
# MaskBatchPropagate
# ---------------------------------------------------------------------------

class MaskBatchPropagate:
    """
    Takes a single mask (from one segmented keyframe) and tiles it across
    all frames of an image batch.

    This is the key node for efficient video workflows: segment one frame,
    propagate the mask, then correct the entire batch — no per-frame segmentation needed.

    For subjects that move significantly between frames, you may need to segment
    a few keyframes and blend masks, but for most video this single-mask approach
    works well and is very fast.
    """

    CATEGORY = "Eric_/Color Correction"
    FUNCTION = "propagate"
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask_batch",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "image_batch": ("IMAGE",),
            }
        }

    def propagate(self, mask: torch.Tensor, image_batch: torch.Tensor):
        image_b, _ = ensure_batch(image_batch)
        B = image_b.shape[0]
        mask_b = ensure_mask_batch(mask, B)
        return (mask_b,)


# ---------------------------------------------------------------------------
# ApplySavedCorrection
# ---------------------------------------------------------------------------

class ApplySavedCorrection:
    """
    Applies a pre-computed correction matrix to an entire image batch.
    Feed in the correction_matrix output from ColorCastRemover and/or
    the correction_params from SkinToneCorrector.

    Workflow for video:
      1. Run ColorCastRemover + SkinToneCorrector on frame 0
      2. Connect their correction outputs here
      3. Feed the full video batch — same correction applied to every frame
      4. Result: temporally consistent color with zero flicker
    """

    CATEGORY = "Eric_/Color Correction"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            },
            "optional": {
                "wb_correction_matrix": ("CONDITIONING",),
                "skin_correction_params": ("CONDITIONING",),
            }
        }

    def apply(self,
              image: torch.Tensor,
              wb_correction_matrix: Optional[list] = None,
              skin_correction_params: Optional[list] = None):

        image_b, was_unbatched = ensure_batch(image)

        # Apply white balance correction if provided
        if wb_correction_matrix is not None:
            try:
                params = wb_correction_matrix[0][0]
                scales = torch.tensor(params["wb_scales"], dtype=torch.float32,
                                      device=image_b.device)
                strength = float(params.get("strength", 1.0))
                image_b = apply_wb_scales(image_b, scales, strength=strength)
            except (KeyError, IndexError, TypeError) as e:
                print(f"[ApplySavedCorrection] Could not parse wb_correction_matrix: {e}")

        # Apply skin hue correction if provided
        if skin_correction_params is not None:
            try:
                params = skin_correction_params[0][0]
                correction_angle = float(params["correction_angle_rad"])
                sat_adjust = float(params.get("sat_adjust", 1.0))

                results = []
                for i in range(image_b.shape[0]):
                    ycbcr = rgb_to_ycbcr(image_b[i])
                    ycbcr = rotate_chrominance(ycbcr, correction_angle)
                    if abs(sat_adjust - 1.0) > 0.001:
                        ycbcr = scale_chrominance(ycbcr, sat_adjust)
                    results.append(ycbcr_to_rgb(ycbcr))
                image_b = torch.stack(results, dim=0)
            except (KeyError, IndexError, TypeError) as e:
                print(f"[ApplySavedCorrection] Could not parse skin_correction_params: {e}")

        if was_unbatched:
            image_b = image_b.squeeze(0)

        return (image_b,)


NODE_CLASS_MAPPINGS = {
    "MaskBatchPropagate": MaskBatchPropagate,
    "ApplySavedCorrection": ApplySavedCorrection,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskBatchPropagate": "Mask Batch Propagate (Eric_)",
    "ApplySavedCorrection": "Apply Saved Correction (Eric_)",
}
