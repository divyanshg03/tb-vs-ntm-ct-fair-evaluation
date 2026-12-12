"""Compare lung masks from three methods on the same cases: classical (threshold+morphology, GPU closing), MobileSAM (GPU), TotalSegmentator/nnU-Net (GPU).
Saves masks to output/seg_test and an overlay figure; prints Dice between methods and lung volumes (mL)."""
import os, sys, time, numpy as np, nibabel as nib, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from dotenv import load_dotenv; load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
from volume import load_case, segment_lungs
from seg_sam import SamLung
from seg_total import lung_mask_total

OUT = os.path.join(os.environ["OUTPUT_DIR"], "seg_test")
dice = lambda a, b: 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def main():
    sam = SamLung()
    fig, ax = plt.subplots(2, 4, figsize=(18, 9))
    for r, case in enumerate(sys.argv[1:]):
        path = f"{os.environ['DATA_ROOT']}/{case}"; tag = case.replace("/", "_")
        v, sp = load_case(path); vox = np.prod(sp) / 1000
        t = time.time(); cl = segment_lungs(v); t_cl = time.time() - t
        zs = np.arange(0, len(v), 4)
        t = time.time(); sm = np.zeros_like(cl)
        for z in zs: sm[z] = sam.slice_mask(v[z])
        t_sam = (time.time() - t) / len(zs) * len(v)
        t = time.time(); tm, aff = lung_mask_total(path); t_tot = time.time() - t
        codes = nib.aff2axcodes(aff)
        # bring TotalSegmentator's [z,y,x] mask into the DICOM [z,y,x] frame: pick the flip of y/x that best matches (4 options, reported)
        best = max(((fy, fx) for fy in (0, 1) for fx in (0, 1)),
                   key=lambda f: dice(np.flip(tm, [a for a, k in zip((1, 2), f) if k]), cl) if tm.shape == cl.shape else -1)
        tm = np.flip(tm, [a for a, k in zip((1, 2), best) if k])
        assert tm.shape == cl.shape, (tm.shape, cl.shape)
        np.savez_compressed(f"{OUT}/masks_{tag}.npz", classical=cl, total=tm, sam=sm, sam_slices=zs)
        s = np.isin(np.arange(len(v)), zs)
        print(f"\n== {case}  shape {v.shape}  total-seg axcodes {codes}, y/x flips used {best}")
        print(f"   lung volume mL: classical {cl.sum()*vox:.0f}   TotalSegmentator {tm.sum()*vox:.0f}   (MobileSAM on every 4th slice)")
        print(f"   Dice classical vs TotalSegmentator (all slices): {dice(cl, tm):.3f}")
        print(f"   Dice MobileSAM vs TotalSegmentator (every 4th slice): {dice(sm[s], tm[s]):.3f};  MobileSAM vs classical: {dice(sm[s], cl[s]):.3f}")
        print(f"   time per case: classical {t_cl:.1f}s, MobileSAM ~{t_sam:.0f}s, TotalSegmentator {t_tot:.0f}s (all GPU-accelerated parts)")
        for j, z in enumerate(np.linspace(len(v) * .3, len(v) * .7, 4).astype(int) // 4 * 4):
            a = ax[r, j]; a.imshow(v[z], cmap="gray", vmin=-1000, vmax=400); a.axis("off")
            a.contour(cl[z], colors="r", linewidths=.7); a.contour(sm[z], colors="c", linewidths=.7); a.contour(tm[z], colors="yellow", linewidths=.7)
            a.set_title(f"{case} z={z}  Dice cls/total={dice(cl[z], tm[z]):.2f}", fontsize=9)
    plt.suptitle("red = classical, cyan = MobileSAM, yellow = TotalSegmentator (nnU-Net)")
    plt.savefig(f"{OUT}/three_methods.png", dpi=60, bbox_inches="tight")


if __name__ == "__main__":  # required: nnU-Net spawns worker processes that re-import this file
    main()
