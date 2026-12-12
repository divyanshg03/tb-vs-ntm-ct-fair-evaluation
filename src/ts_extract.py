"""Step 2: TotalSegmentator lung masks (GPU) + 8x8 grid tiles cut with them, for the 324-patient working set.
Order: GE BrightSpeed patients in fold 2, other BrightSpeed patients, then the other scanners. Resumable (skips finished cases).
Outputs: OUTPUT_DIR/masks_ts/<case>.npz (bit-packed mask) and OUTPUT_DIR/patches_grid_ts/<case>.npz (same format as patches_grid)."""
import os, sys, time, zipfile
import numpy as np, pandas as pd
from dotenv import load_dotenv
from zip_load import case_index, load_case_zip
from seg_ts_fast import lung_mask_ts
from patches_grid import extract_grid

if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    OUT = os.environ["OUTPUT_DIR"]; ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip")
    os.makedirs(f"{OUT}/masks_ts", exist_ok=True); os.makedirs(f"{OUT}/patches_grid_ts", exist_ok=True)
    if os.environ.get("COHORT"):                      # e.g. cohort_ge.csv: any list of cases with a 'case' column
        d = pd.read_csv(f"{OUT}/{os.environ['COHORT']}")
    else:
        d = pd.read_csv(f"{OUT}/diagnose_cases.csv")
        d["prio"] = np.where(d.model == "BrightSpeed", np.where(d.fold == 2, 0, 1), 2)
        d = d.sort_values(["prio", "fold", "case"])
    idx = case_index(ZIP); t0 = time.time(); done = 0
    todo = [c for c in d.case if not os.path.exists(f"{OUT}/patches_grid_ts/{c}.npz")]
    print(f"{len(todo)} of {len(d)} cases to do", flush=True)
    for c in todo:
        t = time.time(); cls, case = c.split("_", 1)
        vol, sp = load_case_zip(ZIP, idx[f"{cls}/{case}"]); t_load = time.time() - t
        m = lung_mask_ts(vol, sp); t_seg = time.time() - t - t_load
        np.savez_compressed(f"{OUT}/masks_ts/{c}.npz", packed=np.packbits(m, axis=None), shape=np.array(m.shape))
        res = extract_grid(vol, m)
        tmp = f"{OUT}/patches_grid_ts/{c}.tmp.npz"
        np.savez_compressed(tmp, spacing=np.array(sp, np.float32), **res); os.replace(tmp, f"{OUT}/patches_grid_ts/{c}.npz")  # atomic: no half files
        done += 1
        print(f"[{done}/{len(todo)}] {c}: {len(res['patches'])} tiles, load {t_load:.0f}s seg {t_seg:.0f}s  ({(time.time()-t0)/60:.0f} min)", flush=True)
