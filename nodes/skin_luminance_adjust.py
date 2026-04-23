"""
skin_luminance_adjust.py
Adjusts the luminance of skin pixels independently of chrominance.

Recommended workflow:
  ColorCastRemover → SkinToneCorrector → SkinLuminanceAdjust

Two-pass design:
  MEASUREMENT: mask-normalized confidence (peak inside mask = 1.0) for
               accurate perceptual skin brightness reading on any skin tone.
  APPLICATION: SAM mask defines outer boundary (feathered). Mask-normalized
               confidence punches exclusion holes for eyes/lips/teeth inside.
               Interior skin pixels are uniform weight 1.0 - no splotching.

Luminance modes:
  target_ire:    User specifies target in Y/IRE space (0-100).
                 Internally converts to L* for perceptually uniform shift,
                 then back to Y. IRE 70 = Y 0.70 as expected.
  manual_offset: Direct additive Y offset (-1.0 to +1.0).
                 Simple, predictable: +0.1 lifts by 0.1 Y units everywhere.
"""

import torch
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
    adjust_luminance,
    mask_to_weights,
    compute_skin_confidence_map,
    normalize_confidence_map,
    normalize_confidence_within_mask,
    build_application_mask,
)


MODES           = ["target_ire", "manual_offset"]
DETECTION_MODES = ["combined", "hsv_auto", "mask_only"]

_THRESHOLD_TOOLTIP = (
    "Skin confidence threshold - behavior depends on detection_mode.\n\n"
    "COMBINED (recommended): pixels inside the SAM mask whose skin confidence "
    "is below this fraction of the PEAK confidence inside the mask are excluded. "
    "Skin-tone-agnostic: 0.10 always means 'exclude the bottom 10% of "
    "skin-likeness for this person' - eyes, teeth, eyebrows - regardless of "
    "complexion. Start at 0.10. Raise to 0.20-0.25 to also exclude lips. "
    "Lower to 0.05 if shadow areas of skin are being incorrectly excluded.\n\n"
    "HSV_AUTO (no mask): threshold applied to raw confidence score (0-1). "
    "Start at 0.25-0.35. Raise to exclude warm backgrounds or clothing."
)

_FEATHER_TOOLTIP = (
    "Softens the outer boundary of the skin selection.\n\n"
    "COMBINED: feathers the SAM mask edge (hairline, shoulder, jaw). "
    "The skin interior stays clean at weight 1.0 - feather only affects the edge.\n\n"
    "HSV_AUTO / MASK_ONLY: feathers the confidence or mask boundary directly."
)


class SkinLuminanceAdjust:
    """
    Adjusts skin brightness without touching color (hue or saturation).

    target_ire mode operates in CIE L* space internally so the shift is
    perceptually uniform, but the slider is in Y/IRE space (0-100) so
    IRE 70 means Y=0.70 as expected by cinematographers.

    manual_offset is a direct additive Y offset - simple and predictable.
    +0.1 adds 0.1 to the Y channel everywhere in the mask.

    Detection modes:
      combined   - (recommended) SAM mask boundary + confidence exclusion inside.
      hsv_auto   - HSV confidence only, no mask. Boundary follows skin color.
      mask_only  - SAM mask feathered directly, no feature exclusion.
    """

    CATEGORY = "Eric_/Color Correction"
    FUNCTION = "adjust"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mode": (MODES, {"default": "manual_offset"}),
                "detection_mode": (DETECTION_MODES, {"default": "mask_only"}),
                "target_ire": ("FLOAT", {
                    "default": 70.0, "min": 0.0, "max": 100.0, "step": 1.0,
                    "display": "slider",
                    "tooltip": (
                        "Target mean skin luminance in IRE (Y-space). "
                        "70 = broadcast standard skin tone. "
                        "The shift is applied perceptually (L* space) so it "
                        "looks uniform across shadow and highlight areas of skin."
                    )
                }),
                "manual_offset": ("FLOAT", {
                    "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01,
                    "display": "slider",
                    "tooltip": (
                        "Direct additive Y offset applied to skin pixels. "
                        "+0.1 lifts by 0.1 Y units (about 10 IRE). "
                        "-0.3 darkens by 0.3 Y units. Full range: -1.0 to +1.0."
                    )
                }),
                "strength": ("FLOAT", {
                    "default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05,
                    "display": "slider"
                }),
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
            },
            "optional": {
                "skin_mask": ("MASK",),
            }
        }

    def adjust(self,
               image: torch.Tensor,
               mode: str,
               detection_mode: str,
               target_ire: float,
               manual_offset: float,
               strength: float,
               skin_threshold: float,
               feather: float,
               skin_mask: Optional[torch.Tensor] = None):

        image_b, was_unbatched = ensure_batch(image)
        B = image_b.shape[0]

        mask_b = None
        if skin_mask is not None:
            mask_b = ensure_mask_batch(skin_mask, B)
            mask_b = resize_mask_to_image(mask_b, image_b)

        results = []
        for i in range(B):
            frame      = image_b[i]
            ycbcr      = rgb_to_ycbcr(frame)
            frame_mask = mask_b[i] if mask_b is not None else None

            measure_weights = self._build_measure_weights(
                frame, frame_mask, detection_mode
            )
            apply_weights = self._build_apply_weights(
                frame, frame_mask, detection_mode, skin_threshold, feather
            )

            if mode == "target_ire":
                # Calculate hidden strength adjustment based on shift magnitude
                if measure_weights is not None:
                    w = measure_weights
                    weight_sum = w.sum().clamp(min=1e-6)
                    current_y = ((ycbcr[..., 0] * w).sum() / weight_sum).item()
                else:
                    current_y = ycbcr[..., 0].mean().item()
                
                target_y = target_ire / 100.0
                shift_mag = abs(target_y - current_y)
                # If darkening (target < current), attenuate more to prevent "painted on" look
                attenuation = 1.0 - (shift_mag * (1.5 if target_y < current_y else 0.5))
                effective_strength = strength * max(0.2, attenuation)
                
                final_apply_weights = (apply_weights * effective_strength).clamp(0.0, 1.0)

                ycbcr = adjust_luminance(
                    ycbcr,
                    target_y=target_y,
                    y_offset=None,
                    measure_weights=measure_weights,
                    apply_weights=final_apply_weights,
                )
            else:  # manual_offset
                # Calculate hidden strength adjustment based on shift magnitude
                shift_mag = abs(manual_offset)
                # If darkening (offset < 0), attenuate more to prevent "painted on" look
                attenuation = 1.0 - (shift_mag * (1.5 if manual_offset < 0 else 0.5))
                effective_strength = strength * max(0.2, attenuation)
                
                final_apply_weights = (apply_weights * effective_strength).clamp(0.0, 1.0)

                ycbcr = adjust_luminance(
                    ycbcr,
                    target_y=None,
                    y_offset=manual_offset,
                    measure_weights=None,
                    apply_weights=final_apply_weights,
                )

            results.append(ycbcr_to_rgb(ycbcr))

        corrected = torch.stack(results, dim=0)
        if was_unbatched:
            corrected = corrected.squeeze(0)

        return (corrected,)

    def _build_measure_weights(self, frame, frame_mask, detection_mode):
        """
        Measurement weights for computing mean luminance.
        Combined: mask-normalized confidence - peak inside mask = 1.0.
        Gives accurate mean L* measurement on any skin tone.
        """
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
                              skin_threshold, feather):
        """
        Application weight map.

        combined: feathered SAM mask (clean outer boundary) with exclusion
                  holes where mask-normalized confidence < skin_threshold.
        hsv_auto: raw confidence binarized at threshold + feathered.
        mask_only: SAM mask feathered directly, no feature exclusion.
        """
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
    "SkinLuminanceAdjust": SkinLuminanceAdjust,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SkinLuminanceAdjust": "Skin Luminance Adjust (Eric_)",
}
