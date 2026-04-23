"""
skin_tone_corrector.py
Rotates skin chrominance to align with the vectorscope skin tone line.

Recommended workflow:
  ColorCastRemover → SkinToneCorrector → SkinLuminanceAdjust

Two-pass design:
  MEASUREMENT: mask-normalized confidence for accurate chrominance centroid
               on any skin tone.
  APPLICATION: SAM mask boundary (feathered) + mask-normalized confidence
               exclusion holes for non-skin features inside.
"""

import torch
import numpy as np
from typing import Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from color_utils import (
    rgb_to_ycbcr,
    ycbcr_to_rgb,
    ensure_batch,
    ensure_mask_batch,
    resize_mask_to_image,
    compute_skin_chrominance_centroid,
    compute_skin_line_deviation,
    compute_skin_confidence_map,
    normalize_confidence_map,
    normalize_confidence_within_mask,
    build_application_mask,
    rotate_chrominance,
    scale_chrominance,
    mask_to_weights,
    SKIN_LINE_ANGLE_RAD,
)


DETECTION_MODES = ["combined", "hsv_auto", "mask_only"]

_THRESHOLD_TOOLTIP = (
    "Skin confidence threshold - behavior depends on detection_mode.\n\n"
    "COMBINED (recommended): pixels inside the SAM mask whose skin confidence "
    "is below this fraction of the PEAK confidence inside the mask are excluded. "
    "Skin-tone-agnostic: 0.10 always means 'exclude the bottom 10% of "
    "skin-likeness for this person' - eyes, teeth, eyebrows - regardless of "
    "complexion. Start at 0.10. Raise to 0.20-0.25 to exclude lips. "
    "Lower to 0.05 if shadow areas of skin are being incorrectly excluded.\n\n"
    "HSV_AUTO (no mask): threshold applied to raw confidence score (0-1). "
    "Start at 0.25-0.35."
)

_FEATHER_TOOLTIP = (
    "Softens the outer boundary of the skin selection.\n\n"
    "COMBINED: feathers the SAM mask edge (hairline, jaw, shoulder). "
    "Skin interior stays clean at weight 1.0.\n\n"
    "HSV_AUTO / MASK_ONLY: feathers the confidence or mask boundary directly."
)


class SkinToneCorrector:
    """
    Rotates the chrominance (hue) of skin pixels to align with the
    vectorscope skin tone line (127° in Cb-Cr space).

    In combined mode, mask-normalized confidence makes the threshold
    skin-tone-agnostic - works correctly on any complexion.

    Detection modes:
      combined   - (recommended) SAM mask boundary + confidence exclusion inside.
      hsv_auto   - HSV confidence only, no mask needed.
      mask_only  - SAM mask feathered directly.

    hue_strength: fraction of computed correction to apply (1.0 = full).
    sat_adjust:   saturation scale (1.0 = no change).
    apply_globally: bypass all masking, correct entire image.
    """

    CATEGORY = "Eric_/Color Correction"
    FUNCTION = "correct"
    RETURN_TYPES = ("IMAGE", "FLOAT", "CONDITIONING")
    RETURN_NAMES = ("image", "hue_delta_deg", "correction_params")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "hue_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "display": "slider"
                }),
                "sat_adjust": ("FLOAT", {
                    "default": 1.0, "min": 0.5, "max": 1.5, "step": 0.02,
                    "display": "slider"
                }),
                "detection_mode": (DETECTION_MODES, {"default": "combined"}),
                "skin_threshold": ("FLOAT", {
                    "default": 0.10, "min": 0.01, "max": 0.90, "step": 0.01,
                    "display": "slider",
                    "tooltip": _THRESHOLD_TOOLTIP,
                }),
                "feather": ("FLOAT", {
                    "default": 8.0, "min": 0.0, "max": 64.0, "step": 1.0,
                    "display": "slider",
                    "tooltip": _FEATHER_TOOLTIP,
                }),
                "apply_globally": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Apply hue rotation to entire image, ignoring all masking."
                }),
            },
            "optional": {
                "skin_mask": ("MASK",),
            }
        }

    def correct(self,
                image: torch.Tensor,
                hue_strength: float,
                sat_adjust: float,
                detection_mode: str,
                skin_threshold: float,
                feather: float,
                apply_globally: bool,
                skin_mask: Optional[torch.Tensor] = None):

        image_b, was_unbatched = ensure_batch(image)
        B = image_b.shape[0]

        mask_b = None
        if skin_mask is not None:
            mask_b = ensure_mask_batch(skin_mask, B)
            mask_b = resize_mask_to_image(mask_b, image_b)

        # Compute correction angle from first frame
        reference_frame = image_b[0]
        ref_mask        = mask_b[0] if mask_b is not None else None
        measure_weights = self._build_measure_weights(
            reference_frame, ref_mask, detection_mode, apply_globally
        )

        ycbcr_ref  = rgb_to_ycbcr(reference_frame)
        centroid_w = measure_weights if measure_weights is not None else \
                     torch.ones(reference_frame.shape[0], reference_frame.shape[1],
                                device=reference_frame.device)

        mean_cb, mean_cr = compute_skin_chrominance_centroid(ycbcr_ref, centroid_w)
        deviation        = compute_skin_line_deviation(mean_cb, mean_cr)
        correction_angle = deviation * hue_strength

        results = []
        for i in range(B):
            frame      = image_b[i]
            ycbcr      = rgb_to_ycbcr(frame)
            frame_mask = mask_b[i] if mask_b is not None else None

            apply_weights = self._build_apply_weights(
                frame, frame_mask, detection_mode,
                skin_threshold, feather, apply_globally
            )

            ycbcr = rotate_chrominance(ycbcr, correction_angle, mask_weights=apply_weights)

            if abs(sat_adjust - 1.0) > 0.001:
                ycbcr = scale_chrominance(ycbcr, sat_adjust, mask_weights=apply_weights)

            results.append(ycbcr_to_rgb(ycbcr))

        corrected = torch.stack(results, dim=0)
        if was_unbatched:
            corrected = corrected.squeeze(0)

        hue_delta_deg     = float(np.rad2deg(correction_angle))
        correction_params = [[{
            "hue_delta_deg":        hue_delta_deg,
            "sat_adjust":           sat_adjust,
            "correction_angle_rad": float(correction_angle),
        }, None]]

        return (corrected, hue_delta_deg, correction_params)

    def _build_measure_weights(self, frame, frame_mask, detection_mode, apply_globally):
        """Mask-normalized confidence for accurate chrominance centroid measurement."""
        if apply_globally:
            return None
        H, W = frame.shape[0], frame.shape[1]
        if detection_mode == "combined":
            confidence = compute_skin_confidence_map(frame, roi_mask=None)
            if frame_mask is not None:
                return normalize_confidence_within_mask(confidence, frame_mask)
            return normalize_confidence_map(confidence)
        elif detection_mode == "hsv_auto":
            confidence = compute_skin_confidence_map(frame, roi_mask=None)
            return normalize_confidence_map(confidence)
        else:  # mask_only
            if frame_mask is not None:
                return frame_mask.float()
            return torch.ones(H, W, device=frame.device)

    def _build_apply_weights(self, frame, frame_mask, detection_mode,
                              skin_threshold, feather, apply_globally):
        """Application weight map - SAM boundary + relative confidence exclusion."""
        if apply_globally:
            return None

        H, W = frame.shape[0], frame.shape[1]

        if detection_mode == "combined":
            if frame_mask is None:
                confidence = compute_skin_confidence_map(frame, roi_mask=None)
                return build_application_mask(confidence, skin_threshold, feather)

            sam_weights = mask_to_weights(frame_mask, feather=feather)
            confidence  = compute_skin_confidence_map(frame, roi_mask=None)
            norm_conf   = normalize_confidence_within_mask(confidence, frame_mask)

            interior  = frame_mask > 0.5
            exclusion = interior & (norm_conf < skin_threshold)

            return (sam_weights * (1.0 - exclusion.float())).clamp(0.0, 1.0)

        elif detection_mode == "hsv_auto":
            confidence = compute_skin_confidence_map(frame, roi_mask=None)
            return build_application_mask(confidence, skin_threshold, feather)

        else:  # mask_only
            if frame_mask is not None:
                return mask_to_weights(frame_mask, feather=feather)
            return torch.ones(H, W, device=frame.device)


NODE_CLASS_MAPPINGS = {
    "SkinToneCorrector": SkinToneCorrector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SkinToneCorrector": "Skin Tone Corrector (Eric_)",
}
