"""Grid tiling: each selected axial slice (512x512) is cut into an 8x8 grid of non-overlapping 64x64 tiles. Every tile is its own
training sample (label = its patient). Tiles with < MIN_LUNG of lung inside are dropped (background/chest wall only)."""
import numpy as np
from patches import PATCH, MAX_SLICES, to_uint8

MIN_LUNG = 0.25


def extract_grid(vol, mask, seed=0, patch=PATCH, max_slices=MAX_SLICES):
    """Flat arrays: patches [N,64,64] uint8, slice_idx [N], tile_rc [N,2] (grid row/col), lung_frac [N]."""
    cand = np.flatnonzero(mask.reshape(len(mask), -1).mean(1) > 0.03)
    if len(cand) == 0:
        return None
    sel = cand[np.linspace(0, len(cand) - 1, min(max_slices, len(cand))).round().astype(int)]
    H, W = vol.shape[1:]
    gh, gw = H // patch, W // patch
    P, Z, RC, LF = [], [], [], []
    for z in sel:
        m = mask[z, :gh * patch, :gw * patch].reshape(gh, patch, gw, patch).mean((1, 3))
        v = to_uint8(vol[z, :gh * patch, :gw * patch]).reshape(gh, patch, gw, patch).transpose(0, 2, 1, 3)
        for r, c in np.argwhere(m >= MIN_LUNG):
            P.append(v[r, c]); Z.append(z); RC.append((r, c)); LF.append(m[r, c])
    if not P:
        return None
    return dict(patches=np.stack(P), slice_idx=np.array(Z, np.int16), tile_rc=np.array(RC, np.int8), lung_frac=np.array(LF, np.float16))
