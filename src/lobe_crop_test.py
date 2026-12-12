"""Does cropping to the lungs ourselves (skipping TotalSegmentator's rough pass) give the same lobes, faster? CPU only."""
import os, time, threading
import numpy as np, psutil, torch
from dotenv import load_dotenv
from zip_load import case_index, load_case_zip
from seg_ts_fast import lobe_labels_ts, lobe_labels_cropped, lung_bbox
from lobe_features import lobe_features

class Peak(threading.Thread):
    def __init__(self): super().__init__(daemon=True); self.peak = 0; self.stop = False
    def run(self):
        p = psutil.Process()
        while not self.stop: self.peak = max(self.peak, p.memory_info().rss); time.sleep(0.2)

if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env")); torch.set_num_threads(10)
    ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip"); idx = case_index(ZIP)
    for c in ("NTM_Case_164", "TB_TB_172"):
        cls, case = c.split("_", 1); vol, sp = load_case_zip(ZIP, idx[f"{cls}/{case}"])
        t = time.time(); bb = lung_bbox(vol, sp); print(f"{c}: lung bbox {bb} of {vol.shape} found in {time.time()-t:.1f}s", flush=True)
        pk = Peak(); pk.start(); t = time.time(); b, bb, crop = lobe_labels_cropped(vol, sp); tb = time.time() - t; pk.stop = True; print(f"   cropped pipeline: {tb:.0f}s, peak RAM {pk.peak/1e9:.1f} GB", flush=True)
        pk = Peak(); pk.start(); t = time.time(); a = lobe_labels_ts(vol, sp, fastest=False, device="cpu"); ta = time.time() - t; pk.stop = True; print(f"   standard pipeline: {ta:.0f}s, peak RAM {pk.peak/1e9:.1f} GB", flush=True)
        z0, z1, y0, y1, x0, x1 = bb; a_c = a[z0:z1, y0:y1, x0:x1]
        dice = [2 * ((a_c == i) & (b == i)).sum() / max(((a_c == i).sum() + (b == i).sum()), 1) for i in range(1, 6)]
        outside = int((a > 0).sum() - (a_c > 0).sum())
        print("   lobe Dice standard vs cropped (LUL LLL RUL RML RLL):", np.round(dice, 3), "| lobe voxels the crop cut off:", outside, flush=True)
        fa, fb = lobe_features(vol, a, sp), lobe_features(crop, b, sp)
        print("   abnormal share standard:", {k.replace('_share_abn', ''): round(fa[k], 3) for k in fa if k.endswith('_share_abn')}, flush=True)
        print("   abnormal share cropped :", {k.replace('_share_abn', ''): round(fb[k], 3) for k in fb if k.endswith('_share_abn')}, flush=True)
