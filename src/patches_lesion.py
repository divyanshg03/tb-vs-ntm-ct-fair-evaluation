"""Lesion-focused patches: per case, the slices with the most non-aerated lung, and per slice the top-scoring
non-overlapping windows (fraction of lung voxels that are ground-glass/consolidation/nodule-like) + a few random context patches."""
import numpy as np
from patches import PATCH, PER_SLICE, MAX_SLICES, MIN_LUNG_FRAC, to_uint8

ABN = (-600, 100)  # HU range counted as abnormal lung (aerated lung is < -700; vessels/airways are thin so contribute little per window)
N_LESION = 12      # rest of the PER_SLICE are random lung patches for context


def _box_frac(m, patch):
    h = patch // 2
    ii = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, W = m.shape
    ys, xs = np.mgrid[h:H - h, h:W - h]
    return (ii[ys + h, xs + h] - ii[ys - h, xs + h] - ii[ys + h, xs - h] + ii[ys - h, xs - h]) / patch ** 2


def extract_lesion(vol, mask, seed=0, patch=PATCH, per_slice=PER_SLICE, max_slices=MAX_SLICES):
    rng = np.random.default_rng(seed)
    h = patch // 2
    abn = (vol >= ABN[0]) & (vol <= ABN[1]) & mask
    burden = abn.reshape(len(abn), -1).sum(1)
    cand = np.flatnonzero(mask.reshape(len(mask), -1).mean(1) > 0.03)
    if len(cand) == 0:
        return None
    sel = np.sort(cand[np.argsort(-burden[cand])[:max_slices]])
    out_p, out_yx, out_f, out_z = [], [], [], []
    for z in sel:
        lung = _box_frac(mask[z].astype(np.float32), patch)
        score = np.where(lung >= MIN_LUNG_FRAC, _box_frac(abn[z].astype(np.float32), patch), -1.0)
        ok = np.argwhere(lung >= MIN_LUNG_FRAC)
        if len(ok) < per_slice:
            continue
        picks, s = [], score.copy()
        for _ in range(N_LESION):  # greedy non-max suppression: windows may overlap by at most half
            i = np.unravel_index(np.argmax(s), s.shape)
            if s[i] < 0:
                break
            picks.append(i)
            s[max(0, i[0] - h):i[0] + h, max(0, i[1] - h):i[1] + h] = -1
        extra = ok[rng.choice(len(ok), per_slice - len(picks), replace=False)]
        pick = np.concatenate([np.array(picks).reshape(-1, 2), extra])
        cy, cx = pick[:, 0] + h, pick[:, 1] + h
        out_p.append(np.stack([to_uint8(vol[z, y - h:y + h, x - h:x + h]) for y, x in zip(cy, cx)]))
        out_yx.append(np.stack([cy, cx], 1))
        out_f.append(lung[pick[:, 0], pick[:, 1]])
        out_z.append(z)
    if not out_p:
        return None
    return dict(patches=np.stack(out_p), yx=np.stack(out_yx).astype(np.int16),
                lung_frac=np.stack(out_f).astype(np.float16), slice_idx=np.array(out_z, np.int16))
