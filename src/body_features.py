"""Body-habitus proxies from three axial slices at the middle of the lungs (no network needed): body width, front-back diameter, body area, fat and soft-tissue
area in the outer 35 mm below the skin. NTM-PD patients are classically older and leaner, so this is real clinical information that the CT carries; like every other
feature it is judged only by the paired within-month AUC. The couch is detached from the body by an erosion/dilation before the largest component is taken."""
import numpy as np
from scipy import ndimage as ndi


def body_features(vol, spacing, bbox):
    """vol int16 [z,y,x] HU; spacing (dz,dy,dx) mm; bbox (z0,z1,y0,y1,x0,x1) of the lungs. Returns a flat dict (NaN-free floats; zeros only if no body was found)."""
    z0, z1 = bbox[0], bbox[1]
    dz, dy, dx = spacing
    px_cm2 = dy * dx / 100.0
    rows = []
    for f in (0.4, 0.5, 0.6):
        z = int(np.clip(z0 + (z1 - z0) * f, 0, vol.shape[0] - 1))
        sl = vol[z].astype(np.float32)
        body = ndi.binary_fill_holes(sl > -300)
        core = ndi.binary_erosion(body, iterations=8)                      # cut the thin connection to the couch
        lab, n = ndi.label(core)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        body = ndi.binary_dilation(lab == sizes.argmax(), iterations=8) & body
        ys, xs = np.nonzero(body)
        if len(ys) < 1000:
            continue
        dist = ndi.distance_transform_edt(body) * min(dx, dy)                # mm below the skin
        outer = body & (dist <= 35.0)
        fat = outer & (sl >= -190) & (sl <= -30)
        soft = outer & (sl > -30) & (sl <= 150)
        rows.append([(xs.max() - xs.min() + 1) * dx, (ys.max() - ys.min() + 1) * dy, body.sum() * px_cm2, fat.sum() * px_cm2, soft.sum() * px_cm2])
    if not rows:
        return dict(body_width_mm=0.0, body_ap_mm=0.0, body_area_cm2=0.0, body_fat_cm2=0.0, body_soft_cm2=0.0, body_fat_frac=0.0, body_ap_over_width=0.0, body_found=0.0)
    w, ap, area, fat, soft = np.mean(rows, axis=0)
    return dict(body_width_mm=float(w), body_ap_mm=float(ap), body_area_cm2=float(area), body_fat_cm2=float(fat), body_soft_cm2=float(soft),
                body_fat_frac=float(fat / max(area, 1e-6)), body_ap_over_width=float(ap / max(w, 1e-6)), body_found=1.0)
