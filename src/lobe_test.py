import os, time, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from dotenv import load_dotenv
from volume import load_case
from seg_ts_fast import lobe_labels_ts
from lobe_features import lobe_features
if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    v, sp = load_case(f"{os.environ['DATA_ROOT']}/NTM/Case_001")
    t = time.time(); lob = lobe_labels_ts(v, sp); print(f"lobes in {time.time()-t:.0f}s, labels {np.unique(lob)}")
    f = lobe_features(v, lob, sp)
    print({k: round(f[k], 3) for k in f if k.endswith(("_vol_ml", "_share_abn"))})
    # orientation check: RML (4) should sit on the patient's right = image LEFT (low column index) in DICOM display
    zs, ys, xs = np.nonzero(lob == 4); zl, yl, xl = np.nonzero(lob == 1)
    print("RML mean column", int(xs.mean()), "| LUL mean column", int(xl.mean()), "-> RML on image left:", xs.mean() < xl.mean())
    print("RUL mean slice idx", int(np.nonzero(lob == 3)[0].mean()), "RLL mean slice idx", int(np.nonzero(lob == 5)[0].mean()), "(upper lobe should be higher index = more cranial)")
    z = int(zs.mean()); fig, a = plt.subplots(figsize=(5, 5)); a.imshow(v[z], cmap="gray", vmin=-1000, vmax=400)
    a.imshow(np.ma.masked_equal(lob[z], 0), cmap="tab10", alpha=.4, vmin=0, vmax=9); a.set_title(f"z={z} 1LUL 2LLL 3RUL 4RML 5RLL"); a.axis("off")
    plt.savefig("../output/seg_test/lobe_check.png", dpi=70, bbox_inches="tight")
