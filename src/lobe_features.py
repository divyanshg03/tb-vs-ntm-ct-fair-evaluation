"""Per-lobe disease-burden and location features from a HU volume + TotalSegmentator lobe map (the classic NTM vs TB discriminators:
right middle lobe / lingula involvement for NTM, apical-posterior upper lobes for TB). HU bins follow common CT conventions:
emphysema < -950, aerated -950..-700, ground glass -700..-300, consolidation/solid -300..100, calcified > 100."""
import numpy as np

LOBES = {1: "LUL", 2: "LLL", 3: "RUL", 4: "RML", 5: "RLL"}
BINS = {"emph": (-2000, -950), "ggo": (-700, -300), "cons": (-300, 100), "abn": (-700, 100), "calc": (100, 3000)}


def _stats(hu):
    if hu.size == 0:
        return {f"frac_{k}": 0.0 for k in BINS} | {"mean_hu": np.nan, "p90_hu": np.nan}
    f = {f"frac_{k}": float(((hu >= lo) & (hu < hi)).mean()) for k, (lo, hi) in BINS.items()}
    return f | {"mean_hu": float(hu.mean()), "p90_hu": float(np.percentile(hu, 90))}


def lobe_features(vol, lobes, spacing):
    """vol int16 [z,y,x] (z ascending = feet->head, y = anterior->posterior), lobes uint8 same shape. Returns flat dict."""
    vox_ml = float(np.prod(spacing)) / 1000
    out, abn_vol = {}, {}
    lung = lobes > 0
    out |= {f"lung_{k}": v for k, v in _stats(vol[lung]).items()}
    out["lung_vol_ml"] = float(lung.sum() * vox_ml)
    for i, name in LOBES.items():
        m = lobes == i
        hu = vol[m]
        out[f"{name}_vol_ml"] = float(m.sum() * vox_ml)
        out[f"{name}_vol_frac"] = float(m.sum() / max(lung.sum(), 1))
        out |= {f"{name}_{k}": v for k, v in _stats(hu).items()}
        abn_vol[name] = float(((hu >= -700) & (hu < 100)).sum())
    tot = sum(abn_vol.values()) or 1.0
    for name in LOBES.values():
        out[f"{name}_share_abn"] = abn_vol[name] / tot          # where the disease is
    out["upper_share_abn"] = (abn_vol["RUL"] + abn_vol["LUL"]) / tot
    out["lower_share_abn"] = (abn_vol["RLL"] + abn_vol["LLL"]) / tot
    # approximate sub-regions: lingula = inferior-anterior part of LUL; apical-posterior = top quarter + posterior half of upper lobes
    z, y, _ = np.nonzero(lobes == 1)
    if len(z):
        ling = (z < np.median(z)) & (y < np.median(y))
        out |= {f"lingula_{k}": v for k, v in _stats(vol[z[ling], y[ling], _[ling]]).items()}
    for name, i in (("RULap", 3), ("LULap", 1)):
        z, y, x = np.nonzero(lobes == i)
        if len(z):
            sel = (z > np.percentile(z, 75)) & (y > np.median(y))
            out |= {f"{name}_{k}": v for k, v in _stats(vol[z[sel], y[sel], x[sel]]).items()}
    out["RML_ling_vs_apical_abn"] = out.get("RML_frac_abn", 0) + out.get("lingula_frac_abn", 0) - out.get("RULap_frac_abn", 0) - out.get("LULap_frac_abn", 0)
    return out
