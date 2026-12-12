"""Extract batches of P patches per axial slice from the lung region of a case."""
import numpy as np

PATCH = 64
PER_SLICE = 16
MAX_SLICES = 40
MIN_LUNG_FRAC = 0.5
WIN = (-1000, 400)  # lung window


def to_uint8(a):
    return np.clip((a.astype(np.float32) - WIN[0]) / (WIN[1] - WIN[0]) * 255, 0, 255).astype(np.uint8)


def extract(vol, mask, seed=0, patch=PATCH, per_slice=PER_SLICE, max_slices=MAX_SLICES):
    """Return dict: patches [S,per_slice,patch,patch] uint8, slice_idx [S], yx [S,per_slice,2], lung_frac."""
    rng = np.random.default_rng(seed)
    area = mask.reshape(len(mask), -1).mean(1)
    cand = np.flatnonzero(area > 0.03)
    if len(cand) == 0:
        return None
    sel = cand[np.linspace(0, len(cand) - 1, min(max_slices, len(cand))).round().astype(int)]
    h = patch // 2
    out_p, out_yx, out_f, out_z = [], [], [], []
    for z in sel:
        m = mask[z].astype(np.float32)
        # fraction of lung inside each patch-sized window, via integral image
        ii = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        H, W = m.shape
        ys, xs = np.mgrid[h:H - h, h:W - h]
        frac = (ii[ys + h, xs + h] - ii[ys - h, xs + h] - ii[ys + h, xs - h] + ii[ys - h, xs - h]) / patch ** 2
        ok = np.argwhere(frac >= MIN_LUNG_FRAC)
        if len(ok) < per_slice:
            continue
        pick = ok[rng.choice(len(ok), per_slice, replace=False)]
        cy, cx = pick[:, 0] + h, pick[:, 1] + h
        out_p.append(np.stack([to_uint8(vol[z, y - h:y + h, x - h:x + h]) for y, x in zip(cy, cx)]))
        out_yx.append(np.stack([cy, cx], 1))
        out_f.append(frac[pick[:, 0], pick[:, 1]])
        out_z.append(z)
    if not out_p:
        return None
    return dict(patches=np.stack(out_p), yx=np.stack(out_yx).astype(np.int16),
                lung_frac=np.stack(out_f).astype(np.float16), slice_idx=np.array(out_z, np.int16))
