import sys, os, numpy as np, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from volume import load_case, segment_lungs
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
case = sys.argv[1]
t = time.time(); vol, sp = load_case(f"{os.environ['DATA_ROOT']}/{case}")
print("shape", vol.shape, "spacing", sp, "load %.1fs" % (time.time() - t))
t = time.time(); m = segment_lungs(vol)
print("lung voxels %.0f mL" % (m.sum() * np.prod(sp) / 1000), "seg %.1fs" % (time.time() - t))
zs = np.linspace(vol.shape[0] * .25, vol.shape[0] * .75, 3).astype(int)
fig, ax = plt.subplots(2, 3, figsize=(12, 8))
for j, z in enumerate(zs):
    ax[0, j].imshow(vol[z], cmap="gray", vmin=-1000, vmax=400)
    ax[1, j].imshow(vol[z], cmap="gray", vmin=-1000, vmax=400)
    ax[1, j].contour(m[z], colors="r", linewidths=.6)
    for a in ax[:, j]: a.axis("off"); a.set_title(f"z={z}")
os.makedirs(os.environ["OUTPUT_DIR"], exist_ok=True)
out = os.path.join(os.environ["OUTPUT_DIR"], case.replace("/", "_") + "_seg.png")
plt.savefig(out, dpi=80, bbox_inches="tight"); print(out)
