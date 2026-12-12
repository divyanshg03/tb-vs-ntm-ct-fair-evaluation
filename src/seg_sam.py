r"""Lung masks with (Mobile)SAM, prompted per slice: SAM is promptable and not trained on CT, so each lung gets a box + a positive point
taken from the two largest enclosed air regions of that slice (threshold + 2D connected components). SAM then refines the boundary.
Weights live in E:/AI_Models/Ultralytics_SAM (Ultralytics weights_dir setting)."""
import numpy as np
from scipy import ndimage as ndi
from ultralytics import SAM
from patches import to_uint8


def lung_prompts(sl):
    """Boxes [x1,y1,x2,y2] and (x,y) points for up to 2 lungs in one HU slice."""
    lab, n = ndi.label(sl < -320)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    sizes = np.bincount(lab.ravel(), minlength=n + 1); sizes[0] = 0; sizes[edge] = 0   # drop air connected to the image border
    keep = [i for i in np.argsort(-sizes)[:2] if sizes[i] > 2000]
    boxes, pts = [], []
    for i in keep:
        ys, xs = np.nonzero(lab == i)
        boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
        d = ndi.distance_transform_edt(lab == i); y, x = np.unravel_index(d.argmax(), d.shape); pts.append([x, y])
    return boxes, pts


class SamLung:
    def __init__(self, weights="E:/AI_Models/Ultralytics_SAM/mobile_sam.pt", device=0):  # always load from E: (bare names would download into the cwd)
        self.m = SAM(weights)
        self.device = device

    def slice_mask(self, sl):
        boxes, pts = lung_prompts(sl)
        out = np.zeros(sl.shape, bool)
        if not boxes:
            return out
        img = np.repeat(to_uint8(sl)[..., None], 3, 2)
        r = self.m(img, bboxes=boxes, points=[[p] for p in pts], labels=[[1]] * len(pts), device=self.device, verbose=False)[0]
        if r.masks is not None:
            out = r.masks.data.cpu().numpy().any(0)
            if out.shape != sl.shape:
                out = np.asarray(__import__("PIL.Image", fromlist=["Image"]).fromarray(out.astype(np.uint8) * 255).resize(sl.shape[::-1])) > 127
        return out
