# Grimm_Video_Preprocessor.py
# ComfyUI custom node: Grimm Video Preprocessor
# - Injects reference still(s) into specific frames of a plate IMAGE batch
# - Blacks out corresponding frames in a mask IMAGE batch (black = keep)

import re
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


def _parse_int_list(s: str) -> List[int]:
    if not s:
        return []
    parts = re.split(r"[,\s]+", s.strip())
    out = []
    for p in parts:
        if not p:
            continue
        out.append(int(p))
    return out


def _parse_mapping(mapping_str: str) -> Dict[int, int]:
    """
    Parses strings like:
      "12:0, 57:1, 103:0"
    Returns {frame_idx: ref_idx}
    """
    mapping_str = (mapping_str or "").strip()
    if not mapping_str:
        return {}
    items = re.split(r"[,\s]+", mapping_str)
    out: Dict[int, int] = {}
    for it in items:
        if not it:
            continue
        if ":" not in it:
            raise ValueError(f"Invalid mapping item '{it}'. Expected 'frame:ref'.")
        f_s, r_s = it.split(":", 1)
        f_i = int(f_s.strip())
        r_i = int(r_s.strip())
        out[f_i] = r_i
    return out


def _ensure_3c(img: torch.Tensor) -> torch.Tensor:
    """
    Ensure last dimension is 3 channels.
    Accepts [..., C] where C can be 1,3,4.
    """
    if img.ndim < 3:
        raise ValueError(f"Expected image tensor with channels last. Got shape={tuple(img.shape)}")

    c = img.shape[-1]
    if c == 3:
        return img
    if c == 4:
        return img[..., :3]
    if c == 1:
        return img.repeat_interleave(3, dim=-1)
    raise ValueError(f"Unsupported channel count C={c}. Expected 1, 3, or 4.")


def _resize_ref_to_hw(ref: torch.Tensor, H: int, W: int, mode: str) -> torch.Tensor:
    """
    ref: [N, h, w, 3] float
    returns: [N, H, W, 3]
    """
    ref = _ensure_3c(ref)

    n, h, w, c = ref.shape
    if h == H and w == W:
        return ref

    # Convert to NCHW for interpolate
    ref_nchw = ref.permute(0, 3, 1, 2)  # [N,3,h,w]

    if mode == "stretch":
        out = F.interpolate(ref_nchw, size=(H, W), mode="bilinear", align_corners=False)
        return out.permute(0, 2, 3, 1)

    if mode == "crop_center":
        # Resize so the smaller dimension fits, then center-crop
        scale = max(H / h, W / w)
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        resized = F.interpolate(ref_nchw, size=(new_h, new_w), mode="bilinear", align_corners=False)

        top = (new_h - H) // 2 if new_h > H else 0
        left = (new_w - W) // 2 if new_w > W else 0
        cropped = resized[:, :, top:top + H, left:left + W]
        # If due to rounding we're short, pad (rare)
        if cropped.shape[-2] != H or cropped.shape[-1] != W:
            pad_h = H - cropped.shape[-2]
            pad_w = W - cropped.shape[-1]
            cropped = F.pad(cropped, (0, max(0, pad_w), 0, max(0, pad_h)))
            cropped = cropped[:, :, :H, :W]
        return cropped.permute(0, 2, 3, 1)

    if mode == "fit_letterbox":
        # Resize so the larger dimension fits, then letterbox with black bars
        scale = min(H / h, W / w)
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        resized = F.interpolate(ref_nchw, size=(new_h, new_w), mode="bilinear", align_corners=False)

        out = torch.zeros((n, 3, H, W), device=ref.device, dtype=ref.dtype)
        top = (H - new_h) // 2
        left = (W - new_w) // 2
        out[:, :, top:top + new_h, left:left + new_w] = resized
        return out.permute(0, 2, 3, 1)

    raise ValueError(f"Unknown resize_mode '{mode}'. Expected: stretch, crop_center, fit_letterbox.")


class GrimmVideoPreprocessor:
    """
    Plate: IMAGE batch [F,H,W,3]
    Mask:  IMAGE batch [F,H,W,3] (AE black bg with white moving shapes)
    Ref:   IMAGE batch [R,h,w,3] or [1,h,w,3]
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plate_frames": ("IMAGE",),
                "mask_frames": ("IMAGE",),
                "reference_images": ("IMAGE",),
                "frame_indices": ("STRING", {"default": "12,57,103"}),
                "frame_to_ref_map": ("STRING", {"default": ""}),
                "resize_mode": (["crop_center", "stretch", "fit_letterbox"], {"default": "crop_center"}),
                "hold_window": ("INT", {"default": 0, "min": 0, "max": 120}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("plate_out", "mask_out")
    FUNCTION = "process"
    CATEGORY = "Grimm/Video"

    def process(
        self,
        plate_frames: torch.Tensor,
        mask_frames: torch.Tensor,
        reference_images: torch.Tensor,
        frame_indices: str,
        frame_to_ref_map: str,
        resize_mode: str,
        hold_window: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        # Validate shapes
        if plate_frames.ndim != 4 or plate_frames.shape[-1] not in (1, 3, 4):
            raise ValueError(f"plate_frames expected shape [F,H,W,C], got {tuple(plate_frames.shape)}")
        if mask_frames.ndim != 4 or mask_frames.shape[-1] not in (1, 3, 4):
            raise ValueError(f"mask_frames expected shape [F,H,W,C], got {tuple(mask_frames.shape)}")

        Fp, H, W, _ = plate_frames.shape
        Fm, Hm, Wm, _ = mask_frames.shape

        if Fp != Fm:
            raise ValueError(f"Plate and mask frame counts differ: plate={Fp}, mask={Fm}")
        if H != Hm or W != Wm:
            raise ValueError(f"Plate and mask resolutions differ: plate={H}x{W}, mask={Hm}x{Wm}")

        # Clone outputs (preserve device/dtype)
        plate_out = plate_frames.clone()
        mask_out = _ensure_3c(mask_frames).clone()

        # Prepare reference images
        ref = _ensure_3c(reference_images)

        # If reference_images is a single frame [H,W,3], Comfy typically still provides [1,H,W,3],
        # but guard anyway:
        if ref.ndim == 3:
            ref = ref.unsqueeze(0)

        R = ref.shape[0]
        ref_resized = _resize_ref_to_hw(ref, H, W, resize_mode)

        mapping = _parse_mapping(frame_to_ref_map)
        indices = _parse_int_list(frame_indices)

        # If mapping provided, use its keys; else use indices list
        target_frames = sorted(mapping.keys()) if mapping else indices

        if not target_frames:
            return plate_out, mask_out

        # Apply injections and blackout
        for fidx in target_frames:
            if fidx < 0 or fidx >= Fp:
                # Silently ignore out-of-range indices to be user-friendly
                continue

            # Determine reference index
            ridx = mapping.get(fidx, 0) if mapping else 0
            ridx = max(0, min(R - 1, ridx))

            # Inject plate frame
            plate_out[fidx] = ref_resized[ridx]

            # Blackout mask frame(s)
            if hold_window and hold_window > 0:
                start = max(0, fidx - hold_window)
                end = min(Fp - 1, fidx + hold_window)
                mask_out[start:end + 1] = 0.0
            else:
                mask_out[fidx] = 0.0

        return plate_out, mask_out


NODE_CLASS_MAPPINGS = {
    "GrimmVideoPreprocessor": GrimmVideoPreprocessor,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GrimmVideoPreprocessor": "Grimm Video Preprocessor",
}
