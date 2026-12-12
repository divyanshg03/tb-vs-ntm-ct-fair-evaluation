"""Load a DICOM case folder into a HU volume and segment the lungs (GPU morphology)."""
import glob
import numpy as np
import pydicom
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_case(folder):
    """Return (volume[z,y,x] in HU as int16, spacing (z,y,x) in mm). Streams slices to keep RAM low."""
    heads = []
    for f in glob.glob(f"{folder}/*.dcm"):
        h = pydicom.dcmread(f, stop_before_pixels=True)
        heads.append((float(h.ImagePositionPatient[2]), f))
    heads.sort()
    vol = None
    for i, (_, f) in enumerate(heads):
        s = pydicom.dcmread(f)
        a = s.pixel_array.astype(np.float32) * float(getattr(s, "RescaleSlope", 1)) + float(getattr(s, "RescaleIntercept", 0))
        if vol is None:
            vol = np.empty((len(heads), *a.shape), np.int16)
            dy, dx = (float(v) for v in s.PixelSpacing)
            th = float(s.SliceThickness)
        vol[i] = np.clip(a, -1024, 3071)
    z = np.diff([p for p, _ in heads])
    dz = float(np.median(np.abs(z))) if len(z) else th
    return vol, (dz, dy, dx)


def _close2d(mask, k):
    """Per-slice binary closing with a k x k kernel, on the GPU via max-pooling; falls back to the CPU if the GPU is out of memory."""
    try:
        m = torch.from_numpy(mask).to(DEV).float().unsqueeze(1)
        out = []
        for chunk in torch.split(m, 16):
            d = F.max_pool2d(chunk, k, 1, k // 2)
            out.append((-F.max_pool2d(-d, k, 1, k // 2)).squeeze(1).gt(0.5).cpu())
        return torch.cat(out).numpy()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        st = np.ones((k, k), bool)
        return np.stack([ndi.binary_closing(s, st) for s in mask])


def segment_lungs(vol, close_px=21):
    """Lung mask: air inside the body, closed so dense consolidation stays inside."""
    air = vol < -320
    lab, n = ndi.label(air)  # 3D connected components
    if n == 0:
        return air
    border = np.unique(np.concatenate([lab[:, 0].ravel(), lab[:, -1].ravel(),
                                       lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    sizes = sum(np.bincount(c.ravel(), minlength=n + 1) for c in np.array_split(lab, 8))  # chunked: avoids a huge int64 copy
    sizes[0] = 0
    sizes[border[border > 0]] = 0  # background air outside the body touches the edges
    if sizes.max() == 0:
        return np.zeros_like(air)
    keep = np.flatnonzero(sizes > 0.1 * sizes.max())
    lut = np.zeros(n + 1, bool)
    lut[keep] = True
    mask = lut[lab]
    mask = _close2d(mask, close_px)
    for i in range(len(mask)):
        mask[i] = ndi.binary_fill_holes(mask[i])
    return mask
