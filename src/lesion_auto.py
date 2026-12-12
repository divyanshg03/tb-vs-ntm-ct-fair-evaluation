"""Automatic lesion masks (no annotations are public): inside the TotalSegmentator lung mask, keep tissue denser than aerated lung
(-700..+200 HU: ground glass, consolidation, nodules), remove thin vessels with a 3D morphological opening (GPU max-pool), drop the
2-voxel rim next to the chest wall, and discard specks. Then, for every 64x64 grid tile already cut (patches_grid_ts), record the
fraction of the tile covered by lesion, so training can focus on lesion tiles.
Outputs per case: OUTPUT_DIR/lesion_auto/<case>.npz with tile_frac [N] (aligned with patches_grid_ts tiles) and lesion stats.
Usage: python lesion_auto.py [n_cases_for_preview]  (env COHORT, default cohort_ge.csv)."""
import os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from dotenv import load_dotenv
from scipy import ndimage as ndi
from zip_load import case_index, load_case_zip

DEV = torch.device("cuda")
HU = (-700, 200)
MIN_VOX = 60          # ~40 mm^3 at 0.7x0.7x1.25 mm


def _pool(x, k, erode):
    p = k // 2
    return -F.max_pool3d(-x, k, 1, p) if erode else F.max_pool3d(x, k, 1, p)


def lesion_mask(vol, lung):
    """vol int16 [z,y,x], lung bool. Returns bool lesion mask (on CPU)."""
    v = torch.from_numpy(vol).to(DEV)
    l = torch.from_numpy(lung).to(DEV)[None, None].half()
    core = _pool(l, 5, True)[0, 0] > 0.5                          # lung minus a 2-voxel rim (pleura / chest-wall partial volume)
    dense = ((v >= HU[0]) & (v <= HU[1]) & core)[None, None].half()
    opened = _pool(_pool(dense, 3, True), 3, False)                # opening, 3x3x3: removes structures thinner than ~3 voxels (small vessels)
    opened = _pool(_pool(opened, 3, True), 3, False)               # twice: removes up to ~5 voxels (~3.5 mm in-plane)
    m = (opened[0, 0] > 0.5).cpu().numpy()
    del v, l, core, dense, opened; torch.cuda.empty_cache()
    lab, n = ndi.label(m)
    if not n:
        return m
    # perihilar zone: big hilar vessels survive the opening, so drop blobs lying mostly in the central band of the chest
    # (middle 40% of the left-right lung extent) within the middle 60% of the lung's head-foot extent
    zs, _, xs = np.nonzero(lung)
    x0, x1 = np.percentile(xs, [1, 99]); z0, z1 = np.percentile(zs, [1, 99])
    hil = np.zeros_like(m)
    hil[int(z0 + .2 * (z1 - z0)):int(z1 - .2 * (z1 - z0)) + 1, :, int(x0 + .3 * (x1 - x0)):int(x1 - .3 * (x1 - x0)) + 1] = True
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    in_hil = np.bincount(lab[hil].ravel(), minlength=n + 1)
    keep = np.flatnonzero((sizes >= MIN_VOX) & (in_hil < 0.5 * sizes)); keep = keep[keep > 0]
    out = np.isin(lab, keep)
    out[hil] = False                       # hilar vessels form long connected trees, so blank the whole hilar box as well
    return out


if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    OUT = os.environ["OUTPUT_DIR"]; ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip")
    os.makedirs(f"{OUT}/lesion_auto", exist_ok=True)
    cases = list(pd.read_csv(f"{OUT}/{os.environ.get('COHORT', 'cohort_ge.csv')}").case)
    preview = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if preview:
        rng = np.random.default_rng(1); cases = list(rng.choice([c for c in cases if c.startswith("NTM")], preview // 2, replace=False)) + \
                                               list(rng.choice([c for c in cases if c.startswith("TB")], preview - preview // 2, replace=False))
    todo = [c for c in cases if preview or not os.path.exists(f"{OUT}/lesion_auto/{c}.npz")]
    print(f"{len(todo)} cases to do", flush=True)
    idx = case_index(ZIP); t0 = time.time()
    for n, c in enumerate(todo, 1):
        cls, case = c.split("_", 1)
        vol, sp = load_case_zip(ZIP, idx[f"{cls}/{case}"])
        mz = np.load(f"{OUT}/masks_ts/{c}.npz"); lung = np.unpackbits(mz["packed"])[: np.prod(mz["shape"])].reshape(mz["shape"]).astype(bool)
        les = lesion_mask(vol, lung)
        g = np.load(f"{OUT}/patches_grid_ts/{c}.npz"); z, rc = g["slice_idx"].astype(int), g["tile_rc"].astype(int)
        frac = np.array([les[zz, r * 64:(r + 1) * 64, cc * 64:(cc + 1) * 64].mean() for zz, (r, cc) in zip(z, rc)], np.float32)
        vox = float(np.prod(sp)) / 1000
        stats = dict(lesion_ml=les.sum() * vox, lung_ml=lung.sum() * vox, lesion_frac=les.sum() / max(lung.sum(), 1), n_comp=int(ndi.label(les)[1]))
        np.savez_compressed(f"{OUT}/lesion_auto/{c}.tmp.npz", tile_frac=frac, **{k: np.float32(v) for k, v in stats.items()})
        os.replace(f"{OUT}/lesion_auto/{c}.tmp.npz", f"{OUT}/lesion_auto/{c}.npz")
        if preview:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            zz = int(np.argmax(les.reshape(len(les), -1).sum(1)))      # slice with most lesion
            fig, ax = plt.subplots(1, 2, figsize=(9, 4.5))
            for a in ax: a.imshow(vol[zz], cmap="gray", vmin=-1000, vmax=400); a.axis("off")
            ax[1].contour(lung[zz], levels=[.5], colors="y", linewidths=.6); ax[1].imshow(np.ma.masked_equal(les[zz], 0), cmap="autumn", alpha=.55)
            ax[0].set_title(f"{c} z={zz}"); ax[1].set_title(f"auto lesion (red) {stats['lesion_ml']:.0f} mL, {100*stats['lesion_frac']:.1f}% of lung")
            plt.savefig(f"{OUT}/seg_test/lesion_{c}.png", dpi=60, bbox_inches="tight"); plt.close(fig)
        print(f"[{n}/{len(todo)}] {c}: lesion {stats['lesion_ml']:.0f} mL ({100*stats['lesion_frac']:.1f}%), {stats['n_comp']} blobs, "
              f"tiles with >=10% lesion: {(frac >= .1).sum()}/{len(frac)} ({(time.time()-t0)/60:.1f} min)", flush=True)
