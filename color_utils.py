"""
color_utils.py - Core color science utilities for Eric_ColorCorrection
All functions operate on torch tensors in float32 [B, H, W, C] or [H, W, C] format
with values in range [0.0, 1.0] unless otherwise noted.
"""

import torch
import numpy as np
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SKIN_LINE_ANGLE_RAD = np.deg2rad(127.0)
SKIN_TARGET_IRE = 0.70

BT601_RGB_TO_YCBCR = torch.tensor([
    [ 0.299,    0.587,    0.114  ],  # Y
    [-0.168736,-0.331264, 0.5    ],  # Cb
    [ 0.5,     -0.418688,-0.081312], # Cr
], dtype=torch.float32)

BT601_YCBCR_TO_RGB = torch.tensor([
    [1.0,  0.0,      1.402   ],  # R
    [1.0, -0.344136,-0.714136],  # G
    [1.0,  1.772,    0.0     ],  # B
], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Color Space Conversions
# ---------------------------------------------------------------------------

def rgb_to_ycbcr(image: torch.Tensor) -> torch.Tensor:
    mat = BT601_RGB_TO_YCBCR.to(image.device)
    return torch.tensordot(image, mat.T, dims=1)


def ycbcr_to_rgb(ycbcr: torch.Tensor) -> torch.Tensor:
    mat = BT601_YCBCR_TO_RGB.to(ycbcr.device)
    return torch.tensordot(ycbcr, mat.T, dims=1).clamp(0.0, 1.0)


def rgb_to_hsv(image: torch.Tensor) -> torch.Tensor:
    """H in [0, 2*pi], S and V in [0, 1]."""
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    maxc = torch.max(image, dim=-1).values
    minc = torch.min(image, dim=-1).values
    v = maxc
    s = torch.where(maxc > 1e-8, (maxc - minc) / maxc, torch.zeros_like(maxc))

    delta = (maxc - minc).clamp(min=1e-8)
    h = torch.zeros_like(maxc)

    mask_r = (maxc == r) & (maxc > 1e-8)
    mask_g = (maxc == g) & (maxc > 1e-8)
    mask_b = (maxc == b) & (maxc > 1e-8)

    h[mask_r] = ((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0
    h[mask_g] = ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0
    h[mask_b] = ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0

    h = h / 6.0 * (2.0 * np.pi)
    return torch.stack([h, s, v], dim=-1)


def hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    h = hsv[..., 0] / (2.0 * np.pi) * 6.0
    s = hsv[..., 1]
    v = hsv[..., 2]

    i = h.long()
    f = h - i.float()
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))

    i = i % 6
    rgb = torch.zeros(*hsv.shape[:-1], 3, device=hsv.device, dtype=hsv.dtype)

    for idx, (rv, gv, bv) in enumerate([(v, t, p), (q, v, p), (p, v, t),
                                         (p, q, v), (t, p, v), (v, p, q)]):
        mask = (i == idx)
        rgb[..., 0][mask] = rv[mask]
        rgb[..., 1][mask] = gv[mask]
        rgb[..., 2][mask] = bv[mask]

    return rgb.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Perceptual Luminance (L*) Conversions
# ---------------------------------------------------------------------------

def y_to_lstar(y: torch.Tensor) -> torch.Tensor:
    """
    Convert normalized Y [0,1] to CIE L* [0,100].
    L* is perceptually uniform - equal steps look equal to the eye.
    Used internally for computing perceptually uniform luminance shifts.
    """
    epsilon = 0.008856
    kappa   = 903.3
    yr = y.clamp(min=0.0)
    f  = torch.where(yr > epsilon,
                     yr.clamp(min=1e-9).pow(1.0 / 3.0),
                     (kappa * yr + 16.0) / 116.0)
    return (116.0 * f - 16.0).clamp(0.0, 100.0)


def lstar_to_y(L: torch.Tensor) -> torch.Tensor:
    """Convert CIE L* [0,100] back to normalized Y [0,1]."""
    epsilon = 0.008856
    kappa   = 903.3
    fy = (L + 16.0) / 116.0
    yr = torch.where(fy > (6.0 / 29.0),
                     fy.pow(3.0),
                     (116.0 * fy - 16.0) / kappa)
    return yr.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Mask Utilities
# ---------------------------------------------------------------------------

def prepare_mask(mask: Optional[torch.Tensor], image: torch.Tensor,
                 threshold: float = 0.5) -> torch.Tensor:
    if mask is None:
        if image.dim() == 4:
            B, H, W = image.shape[0], image.shape[1], image.shape[2]
            return torch.ones(B, H, W, dtype=torch.bool, device=image.device)
        else:
            H, W = image.shape[0], image.shape[1]
            return torch.ones(H, W, dtype=torch.bool, device=image.device)
    return mask > threshold


def mask_to_weights(mask: torch.Tensor, feather: float = 0.0) -> torch.Tensor:
    """Convert boolean or float mask to float weight map [0,1]. feather softens edges."""
    weights = mask.float() if mask.dtype == torch.bool else mask.clone()

    if feather > 0.0:
        kernel_size = max(3, int(feather * 2) | 1)
        padding = kernel_size // 2
        w = weights.unsqueeze(0).unsqueeze(0) if weights.dim() == 2 else weights.unsqueeze(1)
        kernel = torch.ones(1, 1, kernel_size, kernel_size,
                           device=weights.device) / (kernel_size ** 2)
        w = torch.nn.functional.conv2d(w.float(), kernel, padding=padding)
        weights = w.squeeze(0).squeeze(0) if weights.dim() == 2 else w.squeeze(1)

    return weights.clamp(0.0, 1.0)


def expand_mask_to_image(mask_weights: torch.Tensor) -> torch.Tensor:
    return mask_weights.unsqueeze(-1)


def build_application_mask(confidence: torch.Tensor,
                            threshold: float = 0.3,
                            feather: float = 8.0) -> torch.Tensor:
    """
    Binarize confidence at threshold → feather boundary only.
    Used for hsv_auto mode where no SAM mask is available.
    """
    binary = (confidence >= threshold).float()
    if feather > 0.0:
        binary = mask_to_weights(binary, feather=feather)
    return binary.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Skin Detection - HSV confidence map
# ---------------------------------------------------------------------------

SKIN_H_CENTER = np.deg2rad(25.0)
SKIN_H_WIDTH  = np.deg2rad(28.0)
SKIN_S_MIN = 0.10
SKIN_S_MAX = 0.85
SKIN_V_MIN = 0.20
SKIN_V_MAX = 1.00
SKIN_H_MIN = SKIN_H_CENTER - SKIN_H_WIDTH
SKIN_H_MAX = SKIN_H_CENTER + SKIN_H_WIDTH


def compute_skin_confidence_map(image: torch.Tensor,
                                 roi_mask: Optional[torch.Tensor] = None,
                                 h_center: float = SKIN_H_CENTER,
                                 h_width: float = SKIN_H_WIDTH,
                                 s_min: float = SKIN_S_MIN,
                                 s_max: float = SKIN_S_MAX,
                                 v_min: float = SKIN_V_MIN,
                                 v_max: float = SKIN_V_MAX) -> torch.Tensor:
    """
    Soft per-pixel skin confidence score in [0,1].
    Product of H, S, V scores - raw, unnormalized.
    """
    hsv = rgb_to_hsv(image)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    h_dist  = (h - h_center).abs()
    h_dist  = torch.min(h_dist, (2.0 * np.pi) - h_dist)
    h_score = (1.0 - (h_dist / h_width).clamp(0.0, 1.0)) ** 2

    # Soft-gated box for Saturation
    s_fade = 0.05
    s_score = torch.min(
        ((s - (s_min - s_fade)) / s_fade).clamp(0.0, 1.0),
        (((s_max + s_fade) - s) / s_fade).clamp(0.0, 1.0)
    )

    # Soft-gated box for Value
    v_fade = 0.05
    v_score = torch.min(
        ((v - (v_min - v_fade)) / v_fade).clamp(0.0, 1.0),
        (((v_max + v_fade) - v) / v_fade).clamp(0.0, 1.0)
    )

    confidence = h_score * s_score * v_score

    if roi_mask is not None:
        roi = roi_mask.float() if roi_mask.dtype == torch.bool else roi_mask
        confidence = confidence * roi

    return confidence.clamp(0.0, 1.0)


def normalize_confidence_map(confidence: torch.Tensor) -> torch.Tensor:
    """
    Normalize so global peak = 1.0.
    Used for measurement passes without a mask.
    """
    peak = confidence.max()
    if peak > 1e-6:
        return (confidence / peak).clamp(0.0, 1.0)
    return confidence.clamp(0.0, 1.0)


def normalize_confidence_within_mask(confidence: torch.Tensor,
                                      mask: torch.Tensor) -> torch.Tensor:
    """
    Normalize so the peak score INSIDE the mask = 1.0.

    This makes the exclusion threshold skin-tone-agnostic:
    darker skin has lower raw HSV confidence globally, but eyes/lips
    always score much lower than surrounding skin. Normalizing within
    the mask means threshold=0.10 always means 'bottom 10% of this
    person's skin likeness', regardless of their complexion.
    """
    interior      = (mask > 0.5) if mask.dtype != torch.bool else mask
    interior_vals = confidence[interior]

    if interior_vals.numel() == 0:
        return confidence.clamp(0.0, 1.0)

    peak = interior_vals.max()
    if peak > 1e-6:
        normalized = (confidence / peak).clamp(0.0, 1.0)
        normalized = normalized * interior.float()
        return normalized
    return (confidence * interior.float()).clamp(0.0, 1.0)


def detect_skin_hsv(image: torch.Tensor,
                    h_min: float = SKIN_H_MIN,
                    h_max: float = SKIN_H_MAX,
                    s_min: float = SKIN_S_MIN,
                    s_max: float = SKIN_S_MAX,
                    v_min: float = SKIN_V_MIN,
                    v_max: float = SKIN_V_MAX) -> torch.Tensor:
    """Hard HSV threshold skin detection. Returns float mask [0,1]."""
    hsv = rgb_to_hsv(image)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    skin = (
        (h >= h_min) & (h <= h_max) &
        (s >= s_min) & (s <= s_max) &
        (v >= v_min) & (v <= v_max)
    )
    return skin.float()


# ---------------------------------------------------------------------------
# Skin Line / Vectorscope Math
# ---------------------------------------------------------------------------

def compute_skin_chrominance_centroid(
        ycbcr: torch.Tensor,
        mask: torch.Tensor,
        confidence: Optional[torch.Tensor] = None) -> Tuple[float, float]:
    """Mean Cb/Cr of the masked skin region, optionally confidence-weighted."""
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]

    mask_f   = mask.float() if mask.dtype == torch.bool else mask
    combined = mask_f * confidence if confidence is not None else mask_f

    cb_flat = cb.reshape(-1)
    cr_flat = cr.reshape(-1)
    w_flat  = combined.reshape(-1)

    weight_sum = w_flat.sum().item()
    if weight_sum < 1e-6:
        return 0.0, 0.0

    mean_cb = (cb_flat * w_flat).sum().item() / weight_sum
    mean_cr = (cr_flat * w_flat).sum().item() / weight_sum
    return mean_cb, mean_cr


def compute_skin_line_deviation(mean_cb: float, mean_cr: float) -> float:
    current_angle = np.arctan2(mean_cr, mean_cb)
    deviation     = SKIN_LINE_ANGLE_RAD - current_angle
    deviation     = (deviation + np.pi) % (2 * np.pi) - np.pi
    return float(deviation)


def compute_cast_consistency(ycbcr: torch.Tensor,
                              mask: torch.Tensor,
                              confidence: Optional[torch.Tensor] = None) -> float:
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]

    mask_f = mask.float() if mask.dtype == torch.bool else mask
    w      = mask_f * confidence if confidence is not None else mask_f

    w_flat  = w.reshape(-1)
    cb_flat = cb.reshape(-1)
    cr_flat = cr.reshape(-1)

    weight_sum = w_flat.sum().item()
    if weight_sum < 1.0:
        return 1.0

    mean_cb = (cb_flat * w_flat).sum().item() / weight_sum
    mean_cr = (cr_flat * w_flat).sum().item() / weight_sum

    var_cb = ((cb_flat - mean_cb) ** 2 * w_flat).sum().item() / weight_sum
    var_cr = ((cr_flat - mean_cr) ** 2 * w_flat).sum().item() / weight_sum

    combined_std = float((var_cb + var_cr) ** 0.5)
    return float(np.clip(np.exp(-combined_std * 50.0), 0.0, 1.0))


def rotate_chrominance(ycbcr: torch.Tensor,
                       angle_rad: float,
                       mask: Optional[torch.Tensor] = None,
                       mask_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    result = ycbcr.clone()
    cb = result[..., 1]
    cr = result[..., 2]

    cos_a  = np.cos(angle_rad)
    sin_a  = np.sin(angle_rad)
    new_cb = cb * cos_a - cr * sin_a
    new_cr = cb * sin_a + cr * cos_a

    if mask_weights is not None:
        w = mask_weights
        result[..., 1] = cb * (1 - w) + new_cb * w
        result[..., 2] = cr * (1 - w) + new_cr * w
    else:
        result[..., 1] = new_cb
        result[..., 2] = new_cr

    return result


def scale_chrominance(ycbcr: torch.Tensor,
                      scale: float,
                      mask: Optional[torch.Tensor] = None,
                      mask_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    result = ycbcr.clone()
    new_cb = result[..., 1] * scale
    new_cr = result[..., 2] * scale

    if mask_weights is not None:
        w = mask_weights
        result[..., 1] = result[..., 1] * (1 - w) + new_cb * w
        result[..., 2] = result[..., 2] * (1 - w) + new_cr * w
    else:
        result[..., 1] = new_cb
        result[..., 2] = new_cr

    return result


# ---------------------------------------------------------------------------
# White Balance / Color Cast
# ---------------------------------------------------------------------------

def gray_world_correction(image: torch.Tensor,
                          mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is not None:
        mask_f     = mask.float().unsqueeze(-1)
        weight_sum = mask_f.sum().clamp(min=1.0)
        mean_rgb   = (image * mask_f).sum(dim=list(range(image.dim() - 1))) / weight_sum
    else:
        mean_rgb = image.mean(dim=list(range(image.dim() - 1)))

    gray   = mean_rgb.mean()
    scales = (gray / mean_rgb.clamp(min=1e-6)).clamp(0.1, 10.0)
    return scales


def white_patch_correction(image: torch.Tensor,
                            percentile: float = 99.0,
                            mask: Optional[torch.Tensor] = None,
                            clip_threshold: float = 0.97,
                            neutrality_tolerance: float = 0.12,
                            min_brightness: float = 0.6) -> torch.Tensor:
    """
    White patch: brightest neutral pixels should be white. Returns [3] scales.
    Fallback chain relaxes filters if < 100 pixels qualify.
    """
    if mask is not None:
        in_mask = mask.float() > 0.5
    else:
        in_mask = torch.ones(image.shape[:-1], dtype=torch.bool, device=image.device)

    max_channel    = image.max(dim=-1).values
    not_clipped    = max_channel < clip_threshold
    is_bright      = max_channel > min_brightness
    channel_spread = max_channel - image.min(dim=-1).values
    is_neutral     = channel_spread < neutrality_tolerance

    valid_full      = in_mask & not_clipped & is_bright & is_neutral
    valid_no_neut   = in_mask & not_clipped & is_bright
    valid_no_bright = in_mask & not_clipped
    valid_all       = in_mask

    if   valid_full.sum().item()      >= 100: valid = valid_full
    elif valid_no_neut.sum().item()   >= 100: valid = valid_no_neut
    elif valid_no_bright.sum().item() >= 100: valid = valid_no_bright
    else:                                      valid = valid_all

    img_flat     = image.reshape(-1, 3)
    valid_pixels = img_flat[valid.reshape(-1)]

    if valid_pixels.shape[0] > 0:
        bright = torch.quantile(valid_pixels, percentile / 100.0, dim=0).clamp(min=1e-6)
    else:
        bright = torch.quantile(img_flat, percentile / 100.0, dim=0).clamp(min=1e-6)

    return (1.0 / bright).clamp(0.1, 10.0)


def apply_wb_scales(image: torch.Tensor,
                    scales: torch.Tensor,
                    strength: float = 1.0) -> torch.Tensor:
    corrected = (image * scales.to(image.device)).clamp(0.0, 1.0)
    if strength < 1.0:
        corrected = image * (1.0 - strength) + corrected * strength
    return corrected


def skin_guided_wb_correction(image: torch.Tensor,
                               skin_mask: torch.Tensor) -> torch.Tensor:
    ycbcr      = rgb_to_ycbcr(image)
    confidence = compute_skin_confidence_map(image, roi_mask=None)
    mask_f     = skin_mask.float() if skin_mask.dtype == torch.bool else skin_mask

    mean_cb, mean_cr = compute_skin_chrominance_centroid(
        ycbcr, mask_f, confidence=confidence
    )

    if abs(mean_cb) < 1e-6 and abs(mean_cr) < 1e-6:
        return torch.ones(3, device=image.device)

    current_radius = np.sqrt(mean_cb ** 2 + mean_cr ** 2)
    target_cb = current_radius * np.cos(SKIN_LINE_ANGLE_RAD)
    target_cr = current_radius * np.sin(SKIN_LINE_ANGLE_RAD)

    delta_cb = target_cb - mean_cb
    delta_cr = target_cr - mean_cr

    r_scale = float(np.clip(1.0 + delta_cr * 1.402, 0.5, 2.0))
    g_scale = float(np.clip(1.0 - delta_cb * 0.344 - delta_cr * 0.714, 0.5, 2.0))
    b_scale = float(np.clip(1.0 + delta_cb * 1.772, 0.5, 2.0))

    return torch.tensor([r_scale, g_scale, b_scale], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Luminance (Y channel) Operations
# ---------------------------------------------------------------------------

def adjust_luminance(ycbcr: torch.Tensor,
                     target_y: Optional[float],
                     y_offset: Optional[float],
                     measure_weights: Optional[torch.Tensor] = None,
                     apply_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Adjust Y (luminance) channel using a Gamma/Gain approach to preserve 3D form,
    and applies a saturation rolloff to maintain natural skin tones.
    """
    result = ycbcr.clone()
    y = result[..., 0]
    cb = result[..., 1]
    cr = result[..., 2]

    if target_y is not None:
        # ── Target IRE mode: Multiplicative Gain ──────
        # Instead of adding a flat amount to L*, we calculate a gain multiplier.
        # This preserves the contrast ratio (shadows stay relatively dark, highlights pop).
        
        if measure_weights is not None:
            w          = measure_weights
            weight_sum = w.sum().clamp(min=1e-6)
            current_mean_y = ((y * w).sum() / weight_sum).item()
        else:
            current_mean_y = y.mean().item()

        # Prevent division by zero or extreme gains
        current_mean_y = max(current_mean_y, 0.05)
        
        # Calculate the gain required to hit the target
        gain = target_y / current_mean_y
        
        # Apply gain (multiplicative)
        new_y = (y * gain).clamp(0.0, 1.0)
        
        # Calculate luminance shift ratio for saturation rolloff
        # If we brighten (gain > 1), we slightly desaturate. If we darken, we slightly saturate.
        sat_scale = 1.0 / (gain ** 0.5) # Square root softens the saturation shift

    elif y_offset is not None:
        # ── Manual offset mode: Gamma adjustment ────────────────────────
        # Instead of a flat additive offset, we use a gamma curve.
        # Gamma preserves the 0.0 (black) and 1.0 (white) points, adjusting the midtones.
        # A positive offset in the UI means we want it brighter (gamma < 1.0)
        # A negative offset means we want it darker (gamma > 1.0)
        
        # Map offset [-1.0, 1.0] to a reasonable gamma range [0.33, 3.0]
        # offset = 0.0 -> gamma = 1.0 (no change)
        # offset = 0.5 -> gamma = 0.5 (brighter)
        # offset = -0.5 -> gamma = 1.5 (darker)
        gamma = np.exp(-y_offset * 1.5) 
        
        # Apply gamma curve
        new_y = (y.clamp(1e-6, 1.0) ** gamma).clamp(0.0, 1.0)
        
        # Saturation rolloff based on the gamma shift
        sat_scale = 1.0 / (gamma ** -0.5)

    else:
        return result  # no-op if neither argument provided

    # Blend using application weights
    if apply_weights is not None:
        w = apply_weights
        # Blend Luminance
        result[..., 0] = y * (1 - w) + new_y * w
        
        # Blend Saturation (CbCr)
        # Cb and Cr are centered around 0 in this tensor format? 
        # Wait, looking at BT601_RGB_TO_YCBCR, Cb and Cr can be negative.
        # Let's scale them towards 0 (neutral gray).
        new_cb = cb * sat_scale
        new_cr = cr * sat_scale
        result[..., 1] = cb * (1 - w) + new_cb * w
        result[..., 2] = cr * (1 - w) + new_cr * w
    else:
        result[..., 0] = new_y
        result[..., 1] = cb * sat_scale
        result[..., 2] = cr * sat_scale

    return result


# ---------------------------------------------------------------------------
# Diagnostic / Measurement
# ---------------------------------------------------------------------------

def compute_skin_stats(image: torch.Tensor, mask: torch.Tensor) -> dict:
    """Full diagnostic stats, mask-normalized confidence weighted. IRE in L*."""
    ycbcr      = rgb_to_ycbcr(image)
    mask_bool  = prepare_mask(mask, image)
    mask_f     = mask_bool.float()
    confidence = compute_skin_confidence_map(image, roi_mask=None)
    norm_conf  = normalize_confidence_within_mask(confidence, mask_f)

    mean_cb, mean_cr = compute_skin_chrominance_centroid(ycbcr, mask_f, confidence=norm_conf)
    deviation        = compute_skin_line_deviation(mean_cb, mean_cr)
    current_angle    = float(np.arctan2(mean_cr, mean_cb))

    y          = ycbcr[..., 0]
    w_flat     = norm_conf.reshape(-1)
    y_flat     = y.reshape(-1)
    weight_sum = w_flat.sum().item()

    if weight_sum > 1e-6:
        mean_y = (y_flat * w_flat).sum().item() / weight_sum
    else:
        m_flat = mask_f.reshape(-1)
        mean_y = (y_flat * m_flat).sum().item() / max(m_flat.sum().item(), 1.0)

    mean_ire    = float(y_to_lstar(torch.tensor(mean_y)).item())
    consistency = compute_cast_consistency(ycbcr, mask_f, confidence=norm_conf)

    return {
        "mean_cb":             mean_cb,
        "mean_cr":             mean_cr,
        "skin_angle_deg":      float(np.rad2deg(current_angle)),
        "skin_line_angle_deg": float(np.rad2deg(SKIN_LINE_ANGLE_RAD)),
        "deviation_deg":       float(np.rad2deg(deviation)),
        "mean_ire":            mean_ire,
        "target_ire":          float(SKIN_TARGET_IRE * 100.0),
        "pixel_count":         int(mask_f.sum().item()),
        "cast_consistency":    consistency,
    }


# ---------------------------------------------------------------------------
# Batch Utilities
# ---------------------------------------------------------------------------

def ensure_batch(image: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    if image.dim() == 3:
        return image.unsqueeze(0), True
    return image, False


def ensure_mask_batch(mask: torch.Tensor, B: int) -> torch.Tensor:
    if mask.dim() == 2:
        return mask.unsqueeze(0).expand(B, -1, -1)
    if mask.shape[0] == 1 and B > 1:
        return mask.expand(B, -1, -1)
    return mask


def resize_mask_to_image(mask: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    if image.dim() == 4:
        target_h, target_w = image.shape[1], image.shape[2]
    else:
        target_h, target_w = image.shape[0], image.shape[1]

    if mask.dim() == 2:
        mask_h, mask_w = mask.shape[0], mask.shape[1]
    else:
        mask_h, mask_w = mask.shape[-2], mask.shape[-1]

    if mask_h == target_h and mask_w == target_w:
        return mask

    was_2d = mask.dim() == 2
    m = mask.unsqueeze(0).unsqueeze(0) if was_2d else mask.unsqueeze(1)
    m = torch.nn.functional.interpolate(
        m.float(), size=(target_h, target_w),
        mode='bilinear', align_corners=False
    )
    if was_2d:
        return m.squeeze(0).squeeze(0)
    return m.squeeze(1)
