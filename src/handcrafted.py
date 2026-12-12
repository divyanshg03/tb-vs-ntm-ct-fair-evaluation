"""Radiomics-style features per patch (PyRadiomics has no wheel for this Python), named after the paper's:
first-order, GLCM, GLSZM (ZonePercentage, GrayLevelVariance, ...) and GLDM (DependenceVariance, ...).
Patches are uint8 lung-window images; HU = v/255*1400-1000, discretised into 25 bins as in the paper.
Output: OUTPUT_DIR/handcrafted<SET>/<case>.npy [S*16, F] and names.json"""
import os, glob, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from dotenv import load_dotenv
from scipy import ndimage as ndi
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT, SET, NB = os.environ["OUTPUT_DIR"], os.environ.get("SET", ""), 25
NAMES = (["fo_mean_HU", "fo_std", "fo_skew", "fo_kurtosis", "fo_entropy", "fo_p10", "fo_p50", "fo_p90", "fo_iqr",
          "fo_frac_aerated(<-850)", "fo_frac_gg(-850..-500)", "fo_frac_soft(>-500)", "fo_frac_solid(>-100)"]
         + [f"glcm_{p}" for p in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")]
         + [f"glszm_{p}" for p in ("ZonePercentage", "GrayLevelVariance", "ZoneVariance", "SmallAreaEmphasis", "LargeAreaEmphasis", "ZoneEntropy")]
         + [f"gldm_{p}" for p in ("DependenceVariance", "DependenceEntropy", "LargeDependenceEmphasis", "SmallDependenceEmphasis")])
S8 = np.ones((3, 3), int)


def feats(p):
    hu = p.astype(np.float32) / 255 * 1400 - 1000
    q = np.clip((p.astype(np.int32) * NB) // 256, 0, NB - 1)             # 25 equal-width bins over the window
    v = hu.ravel(); h = np.bincount(q.ravel(), minlength=NB) / q.size; nz = h[h > 0]
    f = [v.mean(), v.std(), skew(v), kurtosis(v), -(nz * np.log2(nz)).sum(), *np.percentile(v, [10, 50, 90]),
         np.subtract(*np.percentile(v, [75, 25])), (v < -850).mean(), ((v >= -850) & (v < -500)).mean(), (v >= -500).mean(), (v >= -100).mean()]
    g = graycomatrix(q.astype(np.uint8), [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], NB, symmetric=True, normed=True)
    f += [graycoprops(g, k).mean() for k in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")]
    zs, zg = [], []                                                       # GLSZM: connected zones of equal gray level
    for lvl in np.unique(q):
        lab, n = ndi.label(q == lvl, S8)
        zs.append(np.bincount(lab.ravel())[1:]); zg.append(np.full(n, lvl + 1))
    zs, zg = np.concatenate(zs).astype(np.float64), np.concatenate(zg).astype(np.float64)
    pz = zs / zs.sum(); pg = zg * 0 + 1 / len(zs)
    mg = zg.mean()
    ze = np.unique(zs, return_counts=True)[1] / len(zs)
    f += [len(zs) / q.size, ((zg - mg) ** 2).mean(), ((zs - zs.mean()) ** 2).mean(), (1 / zs ** 2).mean(), (zs ** 2).mean(), -(ze * np.log2(ze)).sum()]
    nb = sum(np.roll(np.roll(q == q, dy, 0), dx, 1) & (np.roll(np.roll(q, dy, 0), dx, 1) == q)   # GLDM: 1 + #equal 8-neighbours
             for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
    d = (nb + 1).ravel(); pd_ = np.bincount(d, minlength=10)[1:] / d.size; j = np.arange(1, len(pd_) + 1); mu = (pd_ * j).sum(); pn = pd_[pd_ > 0]
    f += [(pd_ * (j - mu) ** 2).sum(), -(pn * np.log2(pn)).sum(), (pd_ * j ** 2).sum(), (pd_ / j ** 2).sum()]
    return f


def work(path):
    dst = f"{OUT}/handcrafted{SET}/{os.path.basename(path)[:-4]}.npy"
    if os.path.exists(dst):
        return dst
    P = np.load(path)["patches"].reshape(-1, 64, 64)
    np.save(dst, np.array([feats(p) for p in P], np.float32))
    return dst


if __name__ == "__main__":
    os.makedirs(f"{OUT}/handcrafted{SET}", exist_ok=True)
    assert len(NAMES) == len(feats(np.random.default_rng(0).integers(0, 255, (64, 64)).astype(np.uint8)))
    json.dump(NAMES, open(f"{OUT}/handcrafted_names.json", "w"))
    files = sorted(glob.glob(f"{OUT}/patches{SET}/*.npz"))
    with ProcessPoolExecutor(4) as ex:
        for i, d in enumerate(ex.map(work, files), 1):
            if i % 40 == 0 or i == len(files):
                print(f"{i}/{len(files)}", flush=True)
