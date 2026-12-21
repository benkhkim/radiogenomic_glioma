import os
import re
import sys
import glob
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy import stats
from scipy.spatial import ConvexHull
from skimage import measure
from skimage.feature import graycomatrix, graycoprops

PRE, FLAIR, POST = 0, 1, 2


def load_case(folder):
    files = [f for f in glob.glob(os.path.join(folder, "*.tif")) if not f.endswith("_mask.tif")]
    idx = sorted(files, key=lambda f: int(re.search(r"_(\d+)\.tif$", f).group(1)))
    img = np.stack([tifffile.imread(f) for f in idx]).astype(np.float32)
    msk = np.stack([tifffile.imread(f.replace(".tif", "_mask.tif")) for f in idx]) > 0
    return img, msk


def seq_available(img, ch):
    return not np.array_equal(img[..., ch], img[..., FLAIR])


def brain_mask(img):
    bm = img[..., FLAIR] > 5
    lab, n = ndi.label(bm)
    if n > 1:
        sizes = ndi.sum(bm, lab, range(1, n + 1))
        bm = lab == (np.argmax(sizes) + 1)
    bm = np.stack([ndi.binary_fill_holes(s) for s in bm])
    return bm


def first_order(vals, prefix):
    vals = vals.astype(np.float64)
    if vals.size < 10:
        return {}
    hist, _ = np.histogram(vals, bins=32, range=(0, 1) if vals.max() <= 1 else None)
    p = hist / hist.sum()
    p = p[p > 0]
    return {
        f"{prefix}_mean": vals.mean(),
        f"{prefix}_std": vals.std(),
        f"{prefix}_cv": vals.std() / (vals.mean() + 1e-6),
        f"{prefix}_skew": stats.skew(vals),
        f"{prefix}_kurt": stats.kurtosis(vals),
        f"{prefix}_p10": np.percentile(vals, 10),
        f"{prefix}_p50": np.percentile(vals, 50),
        f"{prefix}_p90": np.percentile(vals, 90),
        f"{prefix}_iqr": np.percentile(vals, 75) - np.percentile(vals, 25),
        f"{prefix}_entropy": -(p * np.log2(p)).sum(),
    }


def glcm_features(vol, mask, prefix, levels=32):
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    acc = {p: [] for p in props}
    w = []
    vals = vol[mask]
    lo, hi = np.percentile(vals, 1), np.percentile(vals, 99)
    for z in np.where(mask.any(axis=(1, 2)))[0]:
        m = mask[z]
        if m.sum() < 20:
            continue
        ys, xs = np.where(m)
        sl = vol[z, ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        mm = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        q = np.clip((sl - lo) / (hi - lo + 1e-6), 0, 1)
        q = (q * (levels - 2)).astype(np.uint8) + 1
        q[~mm] = 0
        g = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=levels, symmetric=True)
        g = g.astype(np.float64)
        g[0, :, :, :] = 0
        g[:, 0, :, :] = 0
        s = g.sum(axis=(0, 1), keepdims=True)
        if np.any(s == 0):
            continue
        g = g / s
        for p in props:
            acc[p].append(np.nanmean(graycoprops(g, p)))
        w.append(m.sum())
    if not w:
        return {}
    w = np.asarray(w, float)
    return {f"{prefix}_glcm_{p}": np.average(np.asarray(acc[p]), weights=w) for p in props}


def shape_features(mask):
    f = {}
    vol = mask.sum()
    f["shape_volume_vox"] = vol
    f["shape_log_volume"] = np.log(vol)
    zs = np.where(mask.any(axis=(1, 2)))[0]
    f["shape_n_slices"] = len(zs)
    areas = mask.sum(axis=(1, 2))
    f["shape_max_area_vox"] = areas.max()
    lab, ncomp = ndi.label(mask)
    f["shape_n_components"] = ncomp
    sizes = np.sort(ndi.sum(mask, lab, range(1, ncomp + 1)))[::-1]
    f["shape_largest_comp_frac"] = sizes[0] / vol

    try:
        verts, faces, _, _ = measure.marching_cubes(np.pad(mask, 1).astype(np.uint8), 0.5)
        sa = measure.mesh_surface_area(verts, faces)
        f["shape_surface_vox"] = sa
        f["shape_sphericity"] = (np.pi ** (1 / 3) * (6 * vol) ** (2 / 3)) / sa
        f["shape_sv_ratio"] = sa / vol
    except Exception:
        pass

    pts = np.argwhere(mask).astype(np.float64)
    c = pts - pts.mean(0)
    ev = np.sort(np.linalg.eigvalsh(np.cov(c.T)))[::-1]
    ev = np.clip(ev, 1e-6, None)
    f["shape_elongation"] = np.sqrt(ev[1] / ev[0])
    f["shape_flatness"] = np.sqrt(ev[2] / ev[0])

    _, vecs = np.linalg.eigh(np.cov(c.T))
    proj = c @ vecs
    radii = (proj.max(0) - proj.min(0)) / 2 + 0.5
    f["shape_bevr"] = vol / (4 / 3 * np.pi * np.prod(radii))

    try:
        hull = ConvexHull(pts)
        f["shape_solidity"] = vol / hull.volume if hull.volume > 0 else np.nan
    except Exception:
        pass

    z = int(np.argmax(areas))
    m2 = ndi.binary_fill_holes(mask[z])
    cont = measure.find_contours(m2.astype(float), 0.5)
    if cont:
        ct = max(cont, key=len)
        cy, cx = np.argwhere(m2).mean(0)
        r = np.hypot(ct[:, 0] - cy, ct[:, 1] - cx)
        ang = np.arctan2(ct[:, 0] - cy, ct[:, 1] - cx)
        bins = np.digitize(ang, np.linspace(-np.pi, np.pi, 11))
        sd_bins = [r[bins == b].std() / (r.mean() + 1e-6) for b in range(1, 11) if (bins == b).sum() > 2]
        f["shape_asd"] = np.mean(sd_bins) if sd_bins else np.nan
        rs = ndi.uniform_filter1d(r, size=max(3, len(r) // 20), mode="wrap")
        f["shape_margin_fluct"] = np.std(r - rs) / (r.mean() + 1e-6)
        perim = np.sum(np.hypot(*np.diff(ct, axis=0).T))
        f["shape_circularity2d"] = 4 * np.pi * m2.sum() / (perim ** 2 + 1e-6)
        props = measure.regionprops(m2.astype(int))[0]
        f["shape_solidity2d"] = props.solidity
    return f


def location_features(mask, bmask):
    f = {}
    pts = np.argwhere(mask)
    bpts = np.argwhere(bmask)
    zc, yc, xc = pts.mean(0)
    bz, by, bx = bpts.mean(0)
    span = bpts.max(0) - bpts.min(0) + 1
    f["loc_lateral_offset"] = abs(xc - bx) / span[2]
    f["loc_ap_position"] = (yc - by) / span[1]
    f["loc_si_position"] = (zc - bz) / span[0]

    side = np.sign(xc - bx)
    f["loc_midline_cross_frac"] = np.mean(np.sign(pts[:, 2] - bx) != side)
    f["loc_tumor_brain_ratio"] = mask.sum() / bmask.sum()
    return f


def intensity_features(img, mask, bmask, avail):
    f = {}

    normal = bmask & ~ndi.binary_dilation(mask, iterations=2)
    names = {PRE: "pre", FLAIR: "flair", POST: "post"}
    nimg = {}
    for ch, nm in names.items():
        if not avail[ch]:
            continue
        v = img[..., ch]
        ref = np.median(v[normal]) + 1e-6
        nimg[ch] = v / ref
        f.update(first_order(nimg[ch][mask], f"{nm}"))
        f.update(glcm_features(v, mask, f"{nm}"))

        ring = ndi.binary_dilation(mask, iterations=3) & ~mask & bmask
        if ring.sum() > 10:
            f[f"{nm}_tumor_ring_ratio"] = nimg[ch][mask].mean() / (nimg[ch][ring].mean() + 1e-6)
    if avail[PRE] and avail[POST]:
        diff = nimg[POST] - nimg[PRE]
        d_t = diff[mask]
        d_n = diff[normal]
        thr = np.percentile(d_n, 95)
        f["enh_mean_diff"] = d_t.mean()
        f["enh_p90_diff"] = np.percentile(d_t, 90)
        f["enh_frac"] = np.mean(d_t > thr)
        f["enh_ratio"] = (nimg[POST][mask].mean()) / (nimg[PRE][mask].mean() + 1e-6)
    return f


def main(root, out_csv):
    rows = []
    cases = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    for i, case in enumerate(cases):
        img, msk = load_case(os.path.join(root, case))
        avail = {PRE: seq_available(img, PRE), FLAIR: True, POST: seq_available(img, POST)}
        bm = brain_mask(img) | msk
        r = {"case_id": case, "Patient": "_".join(case.split("_")[:3]),
             "institution": case.split("_")[1], "n_slices_total": img.shape[0],
             "has_pre": int(avail[PRE]), "has_post": int(avail[POST])}
        if msk.sum() == 0:
            r["empty_mask"] = 1
            rows.append(r)
            continue
        r.update(shape_features(msk))
        r.update(location_features(msk, bm))
        r.update(intensity_features(img, msk, bm, avail))
        rows.append(r)
        print(f"[{i+1}/{len(cases)}] {case} vox={int(msk.sum())} pre={avail[PRE]} post={avail[POST]}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("saved", out_csv, df.shape)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
