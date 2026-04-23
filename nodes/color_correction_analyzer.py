"""
color_correction_analyzer.py
Generates a real vectorscope image and skin diagnostic statistics.
"""

import torch
import numpy as np
from typing import Optional, Tuple
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from color_utils import (
    rgb_to_ycbcr,
    prepare_mask,
    compute_skin_stats,
    compute_skin_confidence_map,
    compute_skin_chrominance_centroid,
    ensure_batch,
    ensure_mask_batch,
    resize_mask_to_image,
    SKIN_LINE_ANGLE_RAD,
)


# ---------------------------------------------------------------------------
# Vectorscope Renderer
# ---------------------------------------------------------------------------

def render_vectorscope(image: torch.Tensor,
                       mask: Optional[torch.Tensor],
                       size: int = 512,
                       dot_brightness: float = 2.5,
                       show_skin_line: bool = True,
                       show_centroid: bool = True) -> torch.Tensor:
    """
    Render a YCbCr vectorscope as an RGB image tensor [1, size, size, 3].

    - Gray dots  = all image pixels (subsampled)
    - Yellow dots = masked/skin pixels
    - Green line  = skin tone line (127 degrees)
    - Red crosshair = confidence-weighted skin chrominance centroid
    - Concentric circles = 25/50/75/100% saturation
    """
    image_b, _ = ensure_batch(image)
    B = image_b.shape[0]

    if mask is not None:
        mask_b = ensure_mask_batch(mask, B)
        mask_b = resize_mask_to_image(mask_b, image_b)
    else:
        mask_b = None

    frame = image_b[0]
    ycbcr = rgb_to_ycbcr(frame)
    cb = ycbcr[..., 1].reshape(-1)
    cr = ycbcr[..., 2].reshape(-1)

    scope = torch.full((size, size, 3), 0.08, dtype=torch.float32)
    center = size // 2

    for frac in [0.25, 0.5, 0.75, 1.0]:
        _draw_circle(scope, center, center, int(frac * center * 0.95),
                     color=[0.18, 0.18, 0.18])

    scope[center, :] = torch.tensor([0.15, 0.15, 0.15])
    scope[:, center] = torch.tensor([0.15, 0.15, 0.15])

    if show_skin_line:
        _draw_line_through_center(scope, SKIN_LINE_ANGLE_RAD,
                                  color=[0.2, 0.55, 0.2], center=center)

    _draw_color_targets(scope, center)

    # Plot all pixels (subsampled)
    max_dots = 80000
    n_pixels = cb.shape[0]
    if n_pixels > max_dots:
        idx = torch.randperm(n_pixels)[:max_dots]
        cb_plot, cr_plot = cb[idx], cr[idx]
    else:
        cb_plot, cr_plot = cb, cr

    _scatter_points(scope, cb_plot, cr_plot, center,
                    color=[0.55, 0.55, 0.55], brightness=dot_brightness * 0.4)

    # Plot masked pixels in yellow
    if mask_b is not None:
        mask_flat = mask_b[0].reshape(-1)
        skin_idx = (mask_flat > 0.5).nonzero(as_tuple=True)[0]
        if len(skin_idx) > 0:
            n_skin = min(len(skin_idx), 20000)
            if len(skin_idx) > n_skin:
                skin_idx = skin_idx[torch.randperm(len(skin_idx))[:n_skin]]
            _scatter_points(scope, cb[skin_idx], cr[skin_idx], center,
                            color=[0.95, 0.85, 0.1], brightness=dot_brightness)

    # Confidence-weighted centroid crosshair
    if show_centroid and mask_b is not None:
        mask_f = mask_b[0].float()
        confidence = compute_skin_confidence_map(frame, roi_mask=None)
        mean_cb, mean_cr = compute_skin_chrominance_centroid(
            ycbcr, mask_f, confidence=confidence
        )
        cx = int(center + mean_cb * center * 1.9)
        cy = int(center - mean_cr * center * 1.9)
        _draw_crosshair(scope, cx, cy, color=[1.0, 0.2, 0.2], size=8)

    return scope.unsqueeze(0).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Drawing Helpers
# ---------------------------------------------------------------------------

def _draw_circle(scope, cx, cy, r, color):
    color_t = torch.tensor(color, dtype=torch.float32)
    H, W = scope.shape[:2]
    angles = torch.linspace(0, 2 * np.pi, max(8, r * 6))
    for a in angles:
        x = int(cx + r * np.cos(a.item()))
        y = int(cy + r * np.sin(a.item()))
        if 0 <= x < W and 0 <= y < H:
            scope[y, x] = color_t


def _draw_line_through_center(scope, angle_rad, color, center):
    color_t = torch.tensor(color, dtype=torch.float32)
    H, W = scope.shape[:2]
    for t in range(-center, center):
        x = int(center + t * np.cos(angle_rad))
        y = int(center - t * np.sin(angle_rad))
        if 0 <= x < W and 0 <= y < H:
            scope[y, x] = color_t


def _draw_color_targets(scope, center):
    targets = {
        'R':  (np.deg2rad(0),   [0.9, 0.2, 0.2]),
        'Yw': (np.deg2rad(60),  [0.9, 0.9, 0.2]),
        'G':  (np.deg2rad(120), [0.2, 0.9, 0.2]),
        'Cy': (np.deg2rad(180), [0.2, 0.9, 0.9]),
        'B':  (np.deg2rad(240), [0.2, 0.2, 0.9]),
        'Mg': (np.deg2rad(300), [0.9, 0.2, 0.9]),
    }
    H, W = scope.shape[:2]
    r = int(center * 0.85)
    for label, (angle, color) in targets.items():
        x = int(center + r * np.cos(angle))
        y = int(center - r * np.sin(angle))
        color_t = torch.tensor(color, dtype=torch.float32)
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                px, py = x + dx, y + dy
                if 0 <= px < W and 0 <= py < H:
                    scope[py, px] = color_t * 0.7


def _scatter_points(scope, cb, cr, center, color, brightness):
    H, W = scope.shape[:2]
    scale = center * 1.9
    xs = (center + cb * scale).long().clamp(0, W - 1)
    ys = (center - cr * scale).long().clamp(0, H - 1)
    color_t = torch.tensor(color, dtype=torch.float32) * brightness
    for i in range(len(xs)):
        x, y = xs[i].item(), ys[i].item()
        scope[y, x] = (scope[y, x] + color_t).clamp(0.0, 1.0)


def _draw_crosshair(scope, cx, cy, color, size=8):
    H, W = scope.shape[:2]
    color_t = torch.tensor(color, dtype=torch.float32)
    for d in range(-size, size + 1):
        for px, py in [(cx + d, cy), (cx, cy + d)]:
            if 0 <= px < W and 0 <= py < H:
                scope[py, px] = color_t


# ---------------------------------------------------------------------------
# ComfyUI Node
# ---------------------------------------------------------------------------

class ColorCorrectionAnalyzer:
    """
    Renders a vectorscope and outputs skin tone diagnostics.

    cast_consistency output: 0.0-1.0 score indicating how uniform the
    lighting is across the skin area.
      ~1.0 = single consistent light source, correction will work well
      ~0.5 = moderate variation, some split lighting
      < 0.4 = strong split lighting or mixed cast - a single global
              correction will be a compromise. Consider running two passes
              with left/right masks, or use apply_globally on SkinToneCorrector
              to handle the dominant cast first.

    Centroid uses HSV confidence weighting so hair, hats, and lips inside
    a dirty mask don't skew the measurement.
    """

    CATEGORY = "Eric_/Color Correction"
    FUNCTION = "analyze"
    RETURN_TYPES = ("IMAGE", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = (
        "vectorscope",
        "skin_deviation_deg",
        "skin_ire",
        "cast_consistency",
        "skin_pixel_count",
        "diagnostics_text",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scope_size": ("INT", {
                    "default": 512, "min": 256, "max": 1024, "step": 128,
                    "display": "slider"
                }),
                "show_skin_line": ("BOOLEAN", {"default": True}),
                "show_centroid": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "skin_mask": ("MASK",),
            }
        }

    def analyze(self,
                image: torch.Tensor,
                scope_size: int,
                show_skin_line: bool,
                show_centroid: bool,
                skin_mask: Optional[torch.Tensor] = None):

        image_b, _ = ensure_batch(image)
        B = image_b.shape[0]

        mask_b = None
        if skin_mask is not None:
            mask_b = ensure_mask_batch(skin_mask, B)
            mask_b = resize_mask_to_image(mask_b, image_b)

        scope_image = render_vectorscope(
            image_b, mask=mask_b, size=scope_size,
            show_skin_line=show_skin_line, show_centroid=show_centroid,
        )

        if mask_b is not None:
            stats = compute_skin_stats(image_b[0], mask_b[0])
        else:
            H, W = image_b.shape[1], image_b.shape[2]
            full_mask = torch.ones(H, W, dtype=torch.float32, device=image_b.device)
            stats = compute_skin_stats(image_b[0], full_mask)

        consistency = stats.get("cast_consistency", 1.0)

        if consistency >= 0.7:
            consistency_label = "good - single light source"
        elif consistency >= 0.4:
            consistency_label = "moderate - some split lighting"
        else:
            consistency_label = "low - split cast detected, single correction is a compromise"

        diag_text = (
            f"Skin angle: {stats['skin_angle_deg']:.1f}° "
            f"(target: {stats['skin_line_angle_deg']:.1f}°)\n"
            f"Deviation: {stats['deviation_deg']:.1f}°\n"
            f"Skin luminance (IRE): {stats['mean_ire']:.1f} "
            f"(target: {stats['target_ire']:.1f})\n"
            f"Cast consistency: {consistency:.2f} - {consistency_label}\n"
            f"Skin pixels: {stats['pixel_count']:,}"
        )

        return (
            scope_image,
            float(stats["deviation_deg"]),
            float(stats["mean_ire"]),
            float(consistency),
            float(stats["pixel_count"]),
            diag_text,
        )


NODE_CLASS_MAPPINGS = {
    "ColorCorrectionAnalyzer": ColorCorrectionAnalyzer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ColorCorrectionAnalyzer": "Color Correction Analyzer (Eric_)",
}
