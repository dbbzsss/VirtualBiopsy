"""Histology-guided multi-core sampling (VB-Hist) and spatial-design comparators.

Provides dual-scale H&E patch embedding extraction via frozen `owkin/phikon-v2`,
within-section exponential kernel mean discrepancy (MMD^2) scoring, robust
pool-standardized combination of geometric and morphological objectives,
literature baselines (KMeans-Centroid, GRTS-Balanced), linear signature scoring,
and risk-tier discordance metrics.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

DEFAULT_PHIKON2_MODEL_ID = "owkin/phikon-v2"
DEFAULT_PHIKON2_REVISION = "2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd"


def ij_to_xy_mm(ij: np.ndarray, pitch_mm: float = 0.1) -> np.ndarray:
    """Convert 10x Visium hexagonal integer lattice (row, col) to physical mm (x, y)."""
    row = ij[:, 0].astype(np.float64)
    col = ij[:, 1].astype(np.float64)
    x = 0.5 * pitch_mm * col
    y = (np.sqrt(3.0) / 2.0) * pitch_mm * row
    return np.column_stack([x, y])


def compute_equivalent_radius_mm(n_mask: int, pitch_mm: float = 0.1) -> float:
    """Compute area-equivalent radius R_eq for a hexagonal Visium tissue mask."""
    spot_area = (np.sqrt(3.0) / 2.0) * (pitch_mm ** 2)
    area = float(n_mask) * spot_area
    return float(np.sqrt(area / np.pi))


def build_morph_repr(emb: np.ndarray, pca_dim: int | None = None, l2_norm: bool = True) -> np.ndarray:
    """Construct a per-section normalized morphological embedding representation."""
    z = np.asarray(emb, dtype=np.float64)
    if l2_norm:
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        z = z / np.maximum(norms, 1e-12)
    if pca_dim is not None and pca_dim < z.shape[1] and z.shape[0] > pca_dim + 2:
        zc = z - z.mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(zc, full_matrices=False)
        z = u[:, :pca_dim] * s[:pca_dim]
        if l2_norm:
            norms = np.linalg.norm(z, axis=1, keepdims=True)
            z = z / np.maximum(norms, 1e-12)
    return z.astype(np.float32)


def build_color_repr(emb_color: np.ndarray) -> np.ndarray:
    """Robustly standardize per-section handcrafted color/texture features and L2-normalize."""
    z = np.asarray(emb_color, dtype=np.float64)
    med = np.median(z, axis=0, keepdims=True)
    mad = np.median(np.abs(z - med), axis=0, keepdims=True) * 1.4826
    z = (z - med) / np.maximum(mad, 1e-6)
    z = np.clip(z, -6.0, 6.0)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    z = z / np.maximum(norms, 1e-12)
    return z.astype(np.float32)


@torch.inference_mode()
def compute_kernel_mmd_sq(
    feat: np.ndarray,
    cand_indices_list: list[np.ndarray],
    n_mask: int,
    device: str | torch.device = "cpu",
    ell_override: float | None = None,
    geom_xy: np.ndarray | None = None,
    geom_ell: float | None = None,
) -> tuple[np.ndarray, float]:
    """Compute exact full-section vs candidate squared MMD^2 under an exponential kernel.

    If ``geom_xy`` is provided, uses the product kernel
    ``exp(-d_geom / geom_ell) * exp(-d_feat / ell_feat)``. Otherwise uses the
    isotropic exponential kernel ``exp(-d_feat / ell_feat)`` with median-heuristic
    bandwidth ``ell_feat`` when ``ell_override`` is None.
    """
    dev = torch.device(device)
    n = int(n_mask)
    z = torch.from_numpy(np.asarray(feat, dtype=np.float32)).to(dev)
    d_feat = torch.cdist(z, z, p=2.0)

    if ell_override is None:
        if n > 1000:
            step = max(1, n // 1000)
            sub = d_feat[::step, ::step]
        else:
            sub = d_feat
        tri = torch.triu_indices(sub.shape[0], sub.shape[1], offset=1, device=dev)
        vals = sub[tri[0], tri[1]]
        ell_feat = float(torch.median(vals).clamp(min=1e-6).item())
    else:
        ell_feat = float(ell_override)

    K = torch.exp(-d_feat / ell_feat)
    del d_feat

    if geom_xy is not None:
        if geom_ell is None or geom_ell <= 0:
            raise ValueError("geom_ell must be positive when geom_xy is supplied.")
        g = torch.from_numpy(np.asarray(geom_xy, dtype=np.float32)).to(dev)
        d_g = torch.cdist(g, g, p=2.0)
        K = K * torch.exp(-d_g / float(geom_ell))
        del d_g, g

    k_bar = K.mean(dim=1)
    k_dd = float(k_bar.mean().item())

    mmd_out = np.full(len(cand_indices_list), np.nan, dtype=np.float64)
    bs = 128
    for s in range(0, len(cand_indices_list), bs):
        sub_c = cand_indices_list[s : s + bs]
        W = np.zeros((len(sub_c), n), dtype=np.float32)
        for bi, idx in enumerate(sub_c):
            idx_arr = np.asarray(idx, dtype=np.int64)
            if len(idx_arr) > 0:
                W[bi, idx_arr] = 1.0 / float(len(idx_arr))
        Wt = torch.from_numpy(W).to(dev)
        KW = Wt @ K
        quad = (KW * Wt).sum(dim=1)
        cross = Wt @ k_bar
        mmd_out[s : s + bs] = (k_dd - 2.0 * cross + quad).cpu().numpy().astype(np.float64)
    return mmd_out, ell_feat


def robust_z_pool(vals: np.ndarray, pool_idx: np.ndarray) -> np.ndarray:
    """Robust median/IQR standardization within a candidate pool."""
    x = np.asarray(vals, dtype=np.float64)[pool_idx]
    med = np.nanmedian(x)
    q25, q75 = np.nanpercentile(x, [25.0, 75.0])
    iqr = q75 - q25
    if iqr < 1e-12:
        sd = np.nanstd(x)
        scale = sd if sd > 1e-12 else 1.0
    else:
        scale = iqr
    return (x - med) / scale


def combine_geom_morph_scores(
    geom_mmd: np.ndarray,
    morph_mmd: np.ndarray,
    pool_idx: np.ndarray,
    alpha: float = 0.75,
) -> np.ndarray:
    """Compute VB-Hist objective J(S) = (1 - alpha) * MMD^2_geom,std + alpha * MMD^2_morph,std."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    g_std = robust_z_pool(geom_mmd, pool_idx)
    m_std = robust_z_pool(morph_mmd, pool_idx)
    return (1.0 - float(alpha)) * g_std + float(alpha) * m_std


def pick_min_tiebreak(
    pool_idx: np.ndarray,
    obj: np.ndarray,
    geom_mmd: np.ndarray | None = None,
    tol: float = 1e-12,
) -> int:
    """Select minimum-objective candidate with deterministic geometric and index tie-breaking."""
    m = np.nanmin(obj)
    tied = np.flatnonzero(obj <= m + tol)
    if len(tied) == 1:
        return int(pool_idx[tied[0]])
    if geom_mmd is not None:
        g_t = geom_mmd[pool_idx[tied]]
        gm = np.nanmin(g_t)
        tied2 = tied[g_t <= gm + tol]
        if len(tied2) > 0:
            tied = tied2
    return int(pool_idx[tied[np.argmin(pool_idx[tied])]])


def compute_kmeans_scores(
    xy_mask: np.ndarray,
    centers_ij: np.ndarray,
    n_cores: int,
    valid_mask: np.ndarray,
    pitch_mm: float = 0.1,
) -> np.ndarray:
    """Score valid multi-core layouts by optimal Hungarian distance to k-means mask centroids."""
    from sklearn.cluster import KMeans

    scores = np.full(len(valid_mask), np.nan, dtype=np.float64)
    if n_cores <= 0 or not np.any(valid_mask):
        return scores
    km = KMeans(n_clusters=n_cores, random_state=0, n_init=10)
    km.fit(xy_mask)
    centroids = km.cluster_centers_

    for ci in np.flatnonzero(valid_mask):
        c_xy = ij_to_xy_mm(centers_ij[ci, :n_cores, :], pitch_mm)
        cost = np.linalg.norm(c_xy[:, None, :] - centroids[None, :, :], axis=2)
        ri, ci_ass = linear_sum_assignment(cost)
        scores[ci] = float(cost[ri, ci_ass].mean())
    return scores


def _assign_grts_quadtree_strata(xy: np.ndarray, n_strata: int) -> np.ndarray:
    """Recursive equal-mass spatial binary partition along the widest axis."""
    n = len(xy)
    strata = np.zeros(n, dtype=np.int32)
    groups = [np.arange(n, dtype=np.int32)]
    while len(groups) < n_strata:
        gi = max(range(len(groups)), key=lambda i: len(groups[i]))
        g = groups.pop(gi)
        if len(g) < 2:
            groups.append(g)
            break
        pts = xy[g]
        span = pts.max(axis=0) - pts.min(axis=0)
        axis = int(np.argmax(span))
        order = np.argsort(pts[:, axis], kind="stable")
        mid = len(g) // 2
        groups.append(g[order[:mid]])
        groups.append(g[order[mid:]])
    for sid, g in enumerate(groups):
        strata[g] = sid
    return strata


def compute_grts_scores(
    xy_mask: np.ndarray,
    cand_indices_list: list[np.ndarray],
    n_cores: int,
) -> np.ndarray:
    """Score candidate layouts by hierarchical GRTS-style spatial stratum L2 discrepancy."""
    k_coarse = max(4, 4 * n_cores)
    s_coarse = _assign_grts_quadtree_strata(xy_mask, k_coarse)
    n_c = int(s_coarse.max()) + 1
    target_c = np.bincount(s_coarse, minlength=n_c).astype(np.float64) / len(xy_mask)

    k_fine = min(len(xy_mask), max(8, 8 * n_cores))
    s_fine = _assign_grts_quadtree_strata(xy_mask, k_fine)
    n_f = int(s_fine.max()) + 1
    target_f = np.bincount(s_fine, minlength=n_f).astype(np.float64) / len(xy_mask)

    scores = np.full(len(cand_indices_list), np.nan, dtype=np.float64)
    for i, idx in enumerate(cand_indices_list):
        if len(idx) == 0:
            continue
        p_c = np.bincount(s_coarse[idx], minlength=n_c).astype(np.float64) / len(idx)
        p_f = np.bincount(s_fine[idx], minlength=n_f).astype(np.float64) / len(idx)
        scores[i] = float(np.sum((p_c - target_c) ** 2) + 0.1 * np.sum((p_f - target_f) ** 2))
    return scores


def score_linear_signature(
    counts_sub: np.ndarray,
    total_sub: np.ndarray,
    weights_vec: np.ndarray,
) -> float:
    """Compute pseudo-bulk linear signature score from pooled raw counts via log1p(CP10K)."""
    den = float(np.sum(total_sub))
    if den <= 0.0:
        return float("nan")
    num = np.asarray(counts_sub, dtype=np.float64).sum(axis=0)
    expr = np.log1p(num * (10000.0 / den))
    return float(expr @ np.asarray(weights_vec, dtype=np.float64))


def compute_discordance_stats(
    ref_scores: np.ndarray,
    pred_scores: np.ndarray,
    cut_med: float | None = None,
    q_thirds: tuple[float, float] | None = None,
    cut_q75: float | None = None,
) -> dict[str, float | int]:
    """Compute RMSE, MAE, Spearman r_s, and median/tertile/Q75 risk-tier flip rates."""
    ref = np.asarray(ref_scores, dtype=np.float64)
    pred = np.asarray(pred_scores, dtype=np.float64)
    ok = np.isfinite(ref) & np.isfinite(pred)
    r, p = ref[ok], pred[ok]
    n = len(r)
    if n < 2:
        return dict(n=n, rmse=np.nan, mae=np.nan, spearman=np.nan, flip_med=np.nan, flip_tertile=np.nan, flip_q75=np.nan)
    rmse = float(np.sqrt(np.mean((p - r) ** 2)))
    mae = float(np.mean(np.abs(p - r)))
    sp = float(spearmanr(r, p).statistic) if np.ptp(r) > 0 and np.ptp(p) > 0 else np.nan
    flip_med = float(np.mean((r >= cut_med) != (p >= cut_med))) if cut_med is not None and np.isfinite(cut_med) else np.nan
    if q_thirds is not None and np.all(np.isfinite(q_thirds)):
        t1, t2 = q_thirds
        flip_tertile = float(np.mean(np.digitize(r, [t1, t2]) != np.digitize(p, [t1, t2])))
    else:
        flip_tertile = np.nan
    flip_q75 = float(np.mean((r >= cut_q75) != (p >= cut_q75))) if cut_q75 is not None and np.isfinite(cut_q75) else np.nan
    return dict(n=n, rmse=rmse, mae=mae, spearman=sp, flip_med=flip_med, flip_tertile=flip_tertile, flip_q75=flip_q75)


def extract_phikon2_spot_embeddings(
    image_rgb: np.ndarray,
    spot_xy_px: np.ndarray,
    um_per_px: float,
    scales_um: tuple[float, ...] = (200.0, 400.0),
    model_id: str = DEFAULT_PHIKON2_MODEL_ID,
    revision: str = DEFAULT_PHIKON2_REVISION,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    patch_size_px: int = 224,
) -> np.ndarray:
    """Extract multi-scale L2-normalized CLS embeddings from frozen owkin/phikon-v2.

    Requires optional dependencies ``pillow`` and ``transformers`` (install via
    ``pip install "virtualbiopsy[histology]"``).
    """
    from PIL import Image
    from transformers import AutoModel

    img = np.asarray(image_rgb, dtype=np.uint8)
    h, w, _ = img.shape
    xy = np.asarray(spot_xy_px, dtype=np.float64)
    dev = torch.device(device)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

    model = AutoModel.from_pretrained(model_id, revision=revision, attn_implementation="sdpa")
    model.to(device=dev, dtype=dtype).eval()

    scale_embs: list[np.ndarray] = []
    with torch.inference_mode():
        for sc in scales_um:
            half_px = max(4, int(round(0.5 * float(sc) / float(um_per_px))))
            patches = np.empty((len(xy), 3, patch_size_px, patch_size_px), dtype=np.float32)
            for i, (cx, cy) in enumerate(xy):
                x0 = int(round(cx)) - half_px
                y0 = int(round(cy)) - half_px
                x1 = x0 + 2 * half_px
                y1 = y0 + 2 * half_px
                # Edge-clamped crop
                xs = np.clip(np.arange(x0, x1), 0, w - 1)
                ys = np.clip(np.arange(y0, y1), 0, h - 1)
                crop = img[np.ix_(ys, xs)]
                pil = Image.fromarray(crop).resize((patch_size_px, patch_size_px), resample=Image.BICUBIC)
                arr = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
                patches[i] = (arr - mean) / std

            out_chunks = []
            for s in range(0, len(xy), batch_size):
                bt = torch.from_numpy(patches[s : s + batch_size]).to(device=dev, dtype=dtype)
                cls = model(pixel_values=bt).last_hidden_state[:, 0, :].float().cpu().numpy()
                out_chunks.append(cls)
            scale_embs.append(np.vstack(out_chunks))

    concat = np.concatenate(scale_embs, axis=1) if len(scale_embs) > 1 else scale_embs[0]
    return build_morph_repr(concat, pca_dim=None, l2_norm=True)
