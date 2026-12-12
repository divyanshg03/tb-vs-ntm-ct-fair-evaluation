import os, time, numpy as np
from dotenv import load_dotenv
from volume import load_case, segment_lungs
from seg_ts_fast import lung_mask_ts

if __name__ == "__main__":  # guard needed: nnU-Net/TotalSegmentator may spawn helpers that re-import this file
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    v, sp = load_case(f"{os.environ['DATA_ROOT']}/TB/TB_020")
    ref = np.load(os.path.join(os.environ["OUTPUT_DIR"], "seg_test", "masks_TB_TB_020.npz"))["total"]
    d = lambda a, b: 2 * (a & b).sum() / (a.sum() + b.sum())
    for k in range(2):
        t = time.time(); m = lung_mask_ts(v, sp); print(f"run {k}: {time.time()-t:.0f}s  voxels {m.sum()}", flush=True)
    print("Dice vs earlier TotalSegmentator mask:", round(d(m, ref), 4), "| vs classical:", round(d(m, segment_lungs(v)), 4), flush=True)
