"""Read a case straight out of archive.zip (no extraction to disk)."""
import io, threading, zipfile
import numpy as np, pydicom


def case_index(zpath):
    """{ 'NTM/Case_001': [member names] } from the zip's central directory."""
    idx = {}
    for n in zipfile.ZipFile(zpath).namelist():
        if n.endswith(".dcm"):
            idx.setdefault(n.rsplit("/", 1)[0], []).append(n)
    return idx


_zf = {}


def _zip(zpath):  # one open ZipFile per process (opening parses the 348k-entry directory)
    if zpath not in _zf:
        _zf[zpath] = zipfile.ZipFile(zpath)
    return _zf[zpath]


def load_case_zip(zpath, members):
    """Return (volume[z,y,x] int16 HU, spacing (z,y,x)). JPEG-lossless decoding dominates, so parallelise across cases."""
    zf = _zip(zpath)
    out = []
    for m in members:
        s = pydicom.dcmread(io.BytesIO(zf.read(m)))
        a = s.pixel_array.astype(np.float32) * float(getattr(s, "RescaleSlope", 1)) + float(getattr(s, "RescaleIntercept", 0))
        out.append((float(s.ImagePositionPatient[2]), np.clip(a, -1024, 3071).astype(np.int16)))
    out.sort(key=lambda t: t[0])
    pos = np.array([t[0] for t in out])
    vol = np.stack([t[1] for t in out])
    dy, dx = (float(v) for v in s.PixelSpacing)
    dz = float(np.median(np.abs(np.diff(pos)))) if len(pos) > 1 else float(s.SliceThickness)
    return vol, (dz, dy, dx)
