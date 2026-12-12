"""CPU-only comparison of TotalSegmentator lobe maps: 3 mm model (fast) vs 6 mm model (fastest). Time, peak memory, agreement of lobes and of per-lobe features."""
import os, time, threading
import numpy as np, pandas as pd, psutil, torch
from dotenv import load_dotenv
from zip_load import case_index, load_case_zip
from seg_ts_fast import lobe_labels_ts
from lobe_features import lobe_features

class Peak(threading.Thread):
    def __init__(self): super().__init__(daemon=True); self.peak = 0; self.stop = False
    def run(self):
        p = psutil.Process()
        while not self.stop: self.peak = max(self.peak, p.memory_info().rss); time.sleep(0.2)

if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env")); torch.set_num_threads(12)
    ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip"); idx = case_index(ZIP)
    cases = ["NTM_Case_081", "NTM_Case_164", "TB_TB_172"]
    for c in cases:
        cls, case = c.split("_", 1)
        t = time.time(); vol, sp = load_case_zip(ZIP, idx[f"{cls}/{case}"]); td = time.time() - t
        res = {}
        for mode, kw in (("3mm", dict(fastest=False)), ("6mm", dict(fastest=True))):
            pk = Peak(); pk.start(); t = time.time()
            lob = lobe_labels_ts(vol, sp, device="cpu", **kw); res[mode] = (lob, time.time() - t, pk.peak / 1e9); pk.stop = True
            print(f"{c} {mode}: decode {td:.0f}s, segment {res[mode][1]:.0f}s on CPU, peak RAM {res[mode][2]:.1f} GB, volume {vol.shape}", flush=True)
        a, b = res["3mm"][0], res["6mm"][0]
        dice = [2 * ((a == i) & (b == i)).sum() / max(((a == i).sum() + (b == i).sum()), 1) for i in range(1, 6)]
        fa, fb = lobe_features(vol, a, sp), lobe_features(vol, b, sp)
        keys = [k for k in fa if k.endswith("_share_abn")] + ["upper_share_abn", "lower_share_abn"]
        print("   lobe Dice 3mm vs 6mm (LUL LLL RUL RML RLL):", np.round(dice, 3))
        print("   per-lobe abnormal share 3mm:", {k.replace('_share_abn', ''): round(fa[k], 3) for k in keys[:5]})
        print("   per-lobe abnormal share 6mm:", {k.replace('_share_abn', ''): round(fb[k], 3) for k in keys[:5]}, flush=True)
