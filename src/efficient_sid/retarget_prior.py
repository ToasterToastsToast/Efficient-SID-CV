"""Training-free single-image structural uniqueness & content-aware retargeting priors.

Purely derived from the single reference image's own patch empirical distribution and directional
gradients -- no external pretrained networks, segmentation models, or learned weights.

Two roles:
1. Content-aware coarse initialization: protect high-uniqueness, high-directional-gradient parts
   (e.g. a single cherry, flower stamen, caterpillar face, apple stems) at ~1:1 aspect ratio
   instead of stretching them 1.5x wide in the fixed coarsest pyramid layer.
2. Per-patch uniqueness quota for the closed-form denoiser: unique parts get an expected usage
   quota of ~1.0 (cannot be stamp-cloned even when the canvas widens), while repetitive textures
   (grass, tabletop, sky, body segments) keep the expanded canvas quota M/N with ~0 penalty.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _smooth_1d(vec: torch.Tensor, radius: int = 4, sigma: float = 2.0) -> torch.Tensor:
    """1-D Gaussian smoothing with replicate boundary padding. ``vec`` is 1-D (L,)."""
    if radius <= 0 or vec.numel() <= 2:
        return vec
    xs = torch.arange(-radius, radius + 1, device=vec.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (xs / max(sigma, 1e-4)) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    padded = F.pad(vec.to(torch.float32).view(1, 1, -1), (radius, radius), mode="replicate")
    return F.conv1d(padded, kernel).view(-1).to(vec.dtype)


@torch.no_grad()
def compute_patch_uniqueness_map(
    image: torch.Tensor,
    max_analysis_short_side: int = 64,
    analysis_patch: int = 9,
    analysis_stride: int = 2,
    sigma_sim: float = 0.14,
) -> torch.Tensor:
    """Compute pixel-level intrinsic patch rarity U(y, x) in [0, 1] from ``image`` (C, H, W) in [-1, 1].

    A patch whose appearance occurs in many *non-overlapping* locations across the image (tabletop,
    grass, plain background, repeated body segments) has many distant neighbours -> low U.
    A patch whose appearance only exists at one spot (a single cherry, flower center, eye/mouth)
    has near-zero distant neighbours -> high U (~1).
    """
    C, H, W = image.shape
    short = min(H, W)
    if short > max_analysis_short_side:
        scale = max_analysis_short_side / float(short)
        ah = max(analysis_patch + 2, int(round(H * scale)))
        aw = max(analysis_patch + 2, int(round(W * scale)))
        work = F.interpolate(
            image.unsqueeze(0).float(), size=(ah, aw), mode="bilinear", align_corners=False
        ).squeeze(0)
    else:
        work = image.float()
        ah, aw = H, W

    p = min(analysis_patch, min(ah, aw) - 1)
    if p % 2 == 0:
        p = max(3, p - 1)
    st = max(1, min(analysis_stride, max(1, (min(ah, aw) - p) // 4)))

    patches = work.unfold(1, p, st).unfold(2, p, st)  # (C, gh, gw, p, p)
    gh, gw = patches.shape[1], patches.shape[2]
    n_patches = gh * gw
    d_dim = C * p * p
    flat = patches.permute(1, 2, 0, 3, 4).contiguous().view(n_patches, d_dim)

    # Pairwise per-dimension squared Euclidean distance: (N, N)
    norms = (flat ** 2).sum(dim=-1, keepdim=True)
    dist2_per_dim = ((norms + norms.T - 2.0 * (flat @ flat.T)) / float(d_dim)).clamp_min(0.0)

    # Mask out self and spatially overlapping grid neighbours so unique parts don't match shifted
    # copies of themselves.
    ys = torch.arange(gh, device=image.device, dtype=torch.float32)
    xs = torch.arange(gw, device=image.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    cy, cx = gy.reshape(-1, 1), gx.reshape(-1, 1)
    excl_radius = max(1.5, (p * 0.65) / float(st))
    non_local_mask = (torch.maximum((cy - cy.T).abs(), (cx - cx.T).abs()) > excl_radius).float()

    sim = torch.exp(-dist2_per_dim / (2.0 * (sigma_sim ** 2))) * non_local_mask
    friend_count = sim.sum(dim=-1)  # (N,)

    # Reference scale: if >= 2.5% of the image matches closely, it is highly repeatable.
    ref_friends = max(1.0, 0.025 * float(n_patches))
    rarity = 1.0 / (1.0 + friend_count / ref_friends)  # in (0, 1]

    # Normalize contrast smoothly into [0, 1]
    lo = torch.quantile(rarity, 0.10)
    hi = torch.quantile(rarity, 0.98)
    if float(hi - lo) > 1e-5:
        rarity = ((rarity - lo) / (hi - lo)).clamp(0.0, 1.0)
    else:
        rarity = torch.zeros_like(rarity)

    rarity_2d = rarity.view(1, 1, gh, gw)
    full_u = F.interpolate(rarity_2d, size=(H, W), mode="bilinear", align_corners=False).squeeze(0)
    return full_u.to(image.dtype)  # (1, H, W)


@torch.no_grad()
def compute_strict_uniqueness_map(
    image: torch.Tensor,
    max_analysis_short_side: int = 64,
    analysis_patch: int = 9,
    analysis_stride: int = 2,
    k_twins: int = 3,
    tau_low: float = 0.032,
    tau_high: float = 0.095,
) -> torch.Tensor:
    """Compute *strict* single-instance uniqueness U_strict(y, x) in [0, 1] WITHOUT quantile
    stretching, using the mean squared distance to the top-k nearest non-overlapping twins.

    Why this differs from ``compute_patch_uniqueness_map``:
    - If an image contains 4-5 similar objects (e.g. 5 crabs, 4 apples, 5 body segments) or large
      textures (grass, tabletop, sand), every patch has >= 3 close non-local twins -> small top-3
      twin distance -> U_strict == 0 everywhere (ZERO false-positive penalty on multi-object rows!).
    - Only genuinely singular parts with < 3 distant twins in the entire image (1 flower stamen,
      1 red cherry, 1 pair of eyes/mouth) have a large top-3 non-local distance -> U_strict -> 1.
    """
    C, H, W = image.shape
    short = min(H, W)
    if short > max_analysis_short_side:
        scale = max_analysis_short_side / float(short)
        ah = max(analysis_patch + 2, int(round(H * scale)))
        aw = max(analysis_patch + 2, int(round(W * scale)))
        work = F.interpolate(
            image.unsqueeze(0).float(), size=(ah, aw), mode="bilinear", align_corners=False
        ).squeeze(0)
    else:
        work = image.float()
        ah, aw = H, W

    p = min(analysis_patch, min(ah, aw) - 1)
    if p % 2 == 0:
        p = max(3, p - 1)
    st = max(1, min(analysis_stride, max(1, (min(ah, aw) - p) // 4)))

    patches = work.unfold(1, p, st).unfold(2, p, st)
    gh, gw = patches.shape[1], patches.shape[2]
    n_patches = gh * gw
    d_dim = C * p * p
    flat = patches.permute(1, 2, 0, 3, 4).contiguous().view(n_patches, d_dim)

    norms = (flat ** 2).sum(dim=-1, keepdim=True)
    dist2_per_dim = ((norms + norms.T - 2.0 * (flat @ flat.T)) / float(d_dim)).clamp_min(0.0)

    ys = torch.arange(gh, device=image.device, dtype=torch.float32)
    xs = torch.arange(gw, device=image.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    cy, cx = gy.reshape(-1, 1), gx.reshape(-1, 1)
    # Exclude self and overlapping/adjacent region (radius ~ 0.85 * patch_size)
    excl_radius = max(2.0, (p * 0.85) / float(st))
    is_local = torch.maximum((cy - cy.T).abs(), (cx - cx.T).abs()) <= excl_radius
    dist2_masked = dist2_per_dim.masked_fill(is_local, 1e6)

    k_eff = min(max(1, k_twins), max(1, n_patches - 1))
    topk_smallest = torch.topk(dist2_masked, k=k_eff, dim=-1, largest=False).values
    valid_twins = topk_smallest.clamp_max(4.0)
    twin_dist = valid_twins.mean(dim=-1)  # (N,)

    # Absolute physical threshold on [-1, 1] RGB MSE: no quantile stretching!
    strict_u = ((twin_dist - tau_low) / max(tau_high - tau_low, 1e-5)).clamp(0.0, 1.0)
    strict_u_2d = strict_u.view(1, 1, gh, gw)
    full_strict = F.interpolate(
        strict_u_2d, size=(H, W), mode="bilinear", align_corners=False
    ).squeeze(0)
    return full_strict.to(image.dtype)  # (1, H, W)


@torch.no_grad()
def _directional_gradient_energy(image: torch.Tensor, axis: str) -> torch.Tensor:
    """Compute smoothed directional derivative magnitude in [0, 1].

    For horizontal widening (axis='x'), vertical/compact boundaries with large |dI/dx| resist
    horizontal stretching, while purely horizontal lines (|dI/dx| ~ 0, e.g. flowerbed rim, tabletop
    lines, carrot edges) are free to extend horizontally without distortion.
    """
    img = image.float().unsqueeze(0)  # (1, C, H, W)
    if axis == "x":
        diff = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        diff = F.pad(diff, (0, 1, 0, 0), mode="replicate")
    else:
        diff = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        diff = F.pad(diff, (0, 0, 0, 1), mode="replicate")

    smoothed = F.avg_pool2d(diff, kernel_size=5, stride=1, padding=2)
    q95 = torch.quantile(smoothed.view(-1), 0.95).clamp_min(1e-5)
    return (smoothed.squeeze(0) / q95).clamp(0.0, 1.0)  # (1, H, W)


@torch.no_grad()
def _axis_warp_coordinates(
    rigidity_1d: torch.Tensor,
    in_len: int,
    out_len: int,
    strength: float = 1.0,
    max_stretch_factor: float = 1.45,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build inverse mapping ``in_coord_of_out`` in [0, 1] of shape (out_len,) and local stretch
    profile ``stretch`` of shape (in_len,).

    When ``out_len > in_len`` (expansion by ratio gamma = out_len / in_len):
    - Rigid columns (high uniqueness + directional gradient) keep stretch >= 1.0 (near 1:1, never
      squashed and barely widened).
    - Extensible columns absorb the extra width, capped at ``gamma * max_stretch_factor`` so a tiny
      margin (like caterpillar's narrow white border) cannot swallow all new space by itself.
    """
    device = rigidity_1d.device
    if out_len == in_len or strength <= 0.0:
        ident = torch.linspace(0.0, 1.0, out_len, device=device, dtype=torch.float32)
        return ident, torch.ones(in_len, device=device, dtype=torch.float32)

    gamma = float(out_len) / float(in_len)
    rig = _smooth_1d(rigidity_1d.float().clamp(0.0, 1.0), radius=max(2, in_len // 20), sigma=max(1.5, in_len / 40.0))
    # Normalize rigidity so the most rigid column reaches ~1 and extensible background reaches ~0
    r_lo, r_hi = torch.quantile(rig, 0.15), torch.quantile(rig, 0.95)
    if float(r_hi - r_lo) > 1e-5:
        rig = ((rig - r_lo) / (r_hi - r_lo)).clamp(0.0, 1.0)

    extensibility = ((1.0 - rig) ** 1.8) + 0.06  # positive everywhere

    if gamma > 1.0:
        s_min = 1.0
        extra = gamma - s_min
        stretch = s_min + extra * (extensibility / extensibility.mean().clamp_min(1e-6))
        # Iteratively cap maximum local stretch and redistribute excess across remaining non-rigid cols
        s_cap = max(gamma + 0.15, gamma * max_stretch_factor)
        for _ in range(4):
            over = (stretch - s_cap).clamp_min(0.0)
            if float(over.sum()) <= 1e-4:
                break
            stretch = stretch.clamp_max(s_cap)
            free_weight = extensibility * (stretch < s_cap - 1e-5).float()
            if float(free_weight.sum()) <= 1e-6:
                free_weight = torch.ones_like(stretch)
            stretch = stretch + over.sum() * (free_weight / free_weight.sum())
    else:
        # Shrinking case: protect rigid columns closer to 1.0 while compressing extensible ones
        s_max = 1.0
        deficit = s_max - gamma
        stretch = s_max - deficit * (extensibility / extensibility.mean().clamp_min(1e-6))
        stretch = stretch.clamp_min(0.25 * gamma)
        stretch = stretch * (gamma / stretch.mean())

    # Blend smoothly with uniform stretch=gamma according to `strength` in [0, 1]
    s_eff = float(min(max(strength, 0.0), 1.0))
    stretch = (1.0 - s_eff) * gamma + s_eff * stretch
    stretch = _smooth_1d(stretch, radius=max(2, in_len // 24), sigma=max(1.2, in_len / 48.0))
    stretch = stretch * (gamma / stretch.mean())

    # Cumulative output position of input pixel centers 0..in_len-1 -> invert onto out_len grid
    cum_edges = torch.zeros(in_len + 1, device=device, dtype=torch.float32)
    cum_edges[1:] = torch.cumsum(stretch, dim=0)
    cum_edges = cum_edges * (float(out_len - 1) / cum_edges[-1].clamp_min(1e-6))
    in_grid_norm = torch.linspace(0.0, 1.0, in_len + 1, device=device, dtype=torch.float32)

    out_targets = torch.linspace(0.0, float(out_len - 1), out_len, device=device, dtype=torch.float32)
    idx_hi = torch.searchsorted(cum_edges, out_targets).clamp(1, in_len)
    idx_lo = idx_hi - 1
    edge_lo = cum_edges[idx_lo]
    edge_hi = cum_edges[idx_hi]
    frac = ((out_targets - edge_lo) / (edge_hi - edge_lo).clamp_min(1e-6)).clamp(0.0, 1.0)
    in_coord_norm = in_grid_norm[idx_lo] + frac * (in_grid_norm[idx_hi] - in_grid_norm[idx_lo])
    return in_coord_norm.clamp(0.0, 1.0), stretch


@torch.no_grad()
def content_aware_retarget_init(
    image: torch.Tensor,
    target_size: Tuple[int, int],
    strength: float = 1.0,
    max_stretch_factor: float = 1.35,
) -> dict:
    """Produce a content-aware resized image for coarse initialization plus uniqueness & warp maps.

    Parameters
    ----------
    image : Tensor (C, H, W) in [-1, 1]
    target_size : (H_out, W_out)
    strength : float in [0, 1]

    Returns
    -------
    dict with keys:
      - ``resized_img`` : Tensor (C, H_out, W_out)
      - ``uniqueness_map`` : Tensor (1, H, W) in [0, 1]
      - ``rigidity_x`` : Tensor (W,)
      - ``rigidity_y`` : Tensor (H,)
      - ``stretch_x`` : Tensor (W,)
      - ``stretch_y`` : Tensor (H,)
      - ``map_x`` : Tensor (W_out,) normalized input x in [0, 1] for each output column
      - ``map_y`` : Tensor (H_out,) normalized input y in [0, 1] for each output row
    """
    C, H, W = image.shape
    out_h, out_w = int(target_size[0]), int(target_size[1])

    u_map = compute_patch_uniqueness_map(image)  # (1, H, W) relative foreground rarity for warp
    strict_u_map = compute_strict_uniqueness_map(image)  # (1, H, W) absolute single-instance map
    gx = _directional_gradient_energy(image, axis="x")  # (1, H, W)
    gy = _directional_gradient_energy(image, axis="y")  # (1, H, W)

    rig_2d_x = (0.60 * u_map.float() + 0.40 * gx.float()).squeeze(0)  # (H, W)
    rig_2d_y = (0.60 * u_map.float() + 0.40 * gy.float()).squeeze(0)  # (H, W)

    # Top-25% pooling along orthogonal axis so compact unique parts (cherries, stems, stamens)
    # are not diluted by empty background above/below them in the same column.
    kx = max(1, H // 4)
    ky = max(1, W // 4)
    rig_x = torch.topk(rig_2d_x, k=kx, dim=0).values.mean(dim=0)  # (W,)
    rig_y = torch.topk(rig_2d_y, k=ky, dim=1).values.mean(dim=1)  # (H,)

    map_x, stretch_x = _axis_warp_coordinates(
        rig_x, W, out_w, strength=strength, max_stretch_factor=max_stretch_factor
    )
    map_y, stretch_y = _axis_warp_coordinates(
        rig_y, H, out_h, strength=strength, max_stretch_factor=max_stretch_factor
    )

    # Resample via bicubic grid_sample in [-1, 1] coordinates
    grid_y = map_y * 2.0 - 1.0
    grid_x = map_x * 2.0 - 1.0
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    sample_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # (1, out_h, out_w, 2)
    warped = F.grid_sample(
        image.float().unsqueeze(0),
        sample_grid,
        mode="bicubic",
        padding_mode="border",
        align_corners=True,
    ).squeeze(0).clamp(-1.0, 1.0).to(image.dtype)

    return {
        "resized_img": warped,
        "uniqueness_map": u_map,
        "strict_uniqueness_map": strict_u_map,
        "rigidity_x": rig_x,
        "rigidity_y": rig_y,
        "stretch_x": stretch_x,
        "stretch_y": stretch_y,
        "map_x": map_x,
        "map_y": map_y,
    }


@torch.no_grad()
def patch_uniqueness_scores(
    uniqueness_map: torch.Tensor,
    scale_hw: Tuple[int, int],
    patch_size: int,
    stride: int = 1,
) -> torch.Tensor:
    """Extract a 1-D uniqueness score in [0, 1] for each reference patch at ``scale_hw``."""
    sh, sw = int(scale_hw[0]), int(scale_hw[1])
    u_scaled = F.interpolate(
        uniqueness_map.float().unsqueeze(0), size=(sh, sw), mode="bilinear", align_corners=False
    ).squeeze(0)  # (1, sh, sw)
    patches = u_scaled.unfold(1, patch_size, stride).unfold(2, patch_size, stride)
    patches = patches.contiguous().view(-1, patch_size * patch_size)  # (N, P*P)
    # Use top-30% mean inside each patch so any patch covering a small unique stem/cherry gets flagged
    k = max(1, (patch_size * patch_size * 3) // 10)
    scores = torch.topk(patches, k=k, dim=-1).values.mean(dim=-1)
    return scores.clamp(0.0, 1.0)
