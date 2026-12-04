"""
Brain Tumor Segmentation with Clinical Explanation — 2.5D Multi-Slice U-Net
--------------------------------------------------------------------------
Upload the four MRI sequences of one patient (BraTS format, NIfTI) and obtain:
  * a 3D segmentation of the tumor sub-regions (necrotic core, edema, enhancing tumor),
  * quantitative measurements (volume, diameter, shape),
  * the approximate anatomical location (hemisphere, brain lobe),
  * Grad-CAM explanations with a reliability indicator,
  * a structured clinical report (text, JSON and PDF).

Run:    streamlit run app.py
Needs:  best_model.pth (trained 2.5D U-Net) in the same folder as this file.
        pip install streamlit torch nibabel numpy scipy scikit-image matplotlib SimpleITK nilearn
        (internet is needed once, the first time, to download the brain atlas used for the location)
"""
import io
import json
import os
import re
import tempfile
import textwrap
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------------------------
# Settings found on the 55 validation patients (Phase 2) — do not change without re-validating
# ---------------------------------------------------------------------------------------------
MODALITIES = ["t1", "t1ce", "t2", "flair"]
MOD_NAMES = {"t1": "T1", "t1ce": "T1ce", "t2": "T2", "flair": "FLAIR", "seg": "Ground truth"}
LABELS = {1: "Necrotic / non-enhancing core", 2: "Peritumoral edema", 3: "Enhancing tumor"}
COLORS = {1: (220, 50, 47), 2: (240, 190, 0), 3: (30, 170, 90)}
REGIONS = {"WT": ("Whole tumor", [1, 2, 3]), "TC": ("Tumor core", [1, 3]), "ET": ("Enhancing tumor", [3])}
LOBES = ["Frontal", "Temporal", "Parietal", "Occipital", "Insula", "Deep"]
MIN_BLOB_VOXELS = 4000          # post-processing: remove 3D tumor blobs smaller than this (largest always kept)
MIN_ET_VOXELS = 300             # post-processing: total enhancing tumor below this is relabelled as core
MIN_TUMOR_VOXELS = 100          # below this (~0.1 cm3) no tumor is reported
RELIABILITY_THRESHOLD = 40      # % of Grad-CAM inside the predicted tumor needed for "consistent"
TTA_FLIPS = [(), (2,), (3,), (2, 3)]   # none, left-right, front-back, both


# =============================================================================================
# 1. Pure analysis functions (no Streamlit / PyTorch)
# =============================================================================================
def zscore_brain(vol):
    brain = vol > 0
    out = np.zeros_like(vol, dtype=np.float32)
    if brain.any():
        out[brain] = (vol[brain] - vol[brain].mean()) / (vol[brain].std() + 1e-8)
    return out


def remove_small_components(pred, min_size):
    """Delete 3D tumor blobs smaller than min_size voxels; the largest blob is always kept."""
    from scipy import ndimage
    if min_size <= 0 or not pred.any():
        return pred, 0
    lab, n = ndimage.label(pred > 0, structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_size
    keep[1 + sizes.argmax()] = True
    out = pred.copy()
    out[~keep[lab]] = 0
    return out, int((~keep[1:]).sum())


def relabel_small_et(pred, thr):
    """If the total enhancing tumor is smaller than thr voxels, relabel it as necrotic core (3 -> 1)."""
    n_et = int((pred == 3).sum())
    if thr > 0 and 0 < n_et < thr:
        pred = pred.copy()
        pred[pred == 3] = 1
        return pred, n_et
    return pred, 0


def apply_affine(affine, ijk):
    return np.asarray(ijk, float) @ affine[:3, :3].T + affine[:3, 3]


def to_sitk(arr, affine):
    """NumPy volume + NIfTI affine -> SimpleITK image (via a temporary file; works on Windows, Linux, macOS)."""
    import nibabel as nib
    import SimpleITK as sitk
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "volume.nii.gz")
        nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), affine), path)
        img = sitk.ReadImage(path, sitk.sitkFloat32)
        img = sitk.Image(img)            # copy into memory so the file can be deleted
    return img


def measure_region(mask, spacing):
    """Volume, maximum diameter, surface, sphericity and elongation of one binary 3D region."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist
    from skimage import measure
    n = int(mask.sum())
    if n == 0:
        return dict(volume_cm3=0.0, max_diameter_mm=0.0, surface_cm2=0.0, sphericity=float("nan"),
                    elongation=float("nan"))
    spacing = np.asarray(spacing, float)
    vox = np.argwhere(mask)
    pts = vox * spacing
    vol_mm3 = n * float(np.prod(spacing))
    try:
        hull = pts[ConvexHull(pts).vertices] if n >= 4 else pts
    except Exception:
        hull = pts[np.random.default_rng(0).choice(n, min(n, 3000), replace=False)]
    dmax = float(pdist(hull).max()) if len(hull) > 1 else 0.0
    lo, hi = vox.min(0), vox.max(0) + 1
    sub = np.pad(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1).astype(np.uint8)
    verts, faces, _, _ = measure.marching_cubes(sub, 0.5, spacing=tuple(spacing))
    area = float(measure.mesh_surface_area(verts, faces))
    sph = float((np.pi ** (1 / 3)) * (6 * vol_mm3) ** (2 / 3) / area) if area > 0 else float("nan")
    ev = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1] if n > 3 else np.array([1.0, 1.0, 1.0])
    elong = float(np.sqrt(ev[0] / ev[1])) if ev[1] > 0 else float("nan")
    return dict(volume_cm3=vol_mm3 / 1000, max_diameter_mm=dmax, surface_cm2=area / 100,
                sphericity=sph, elongation=elong)


def region_name(k):
    return {"Deep": "deep structures", "Insula": "the insula"}.get(k, f"the {k.lower()} lobe")


def join_and(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def report_sections(r):
    """Radiology-style findings (paragraphs) and impression (numbered items) from a report dictionary."""
    if not r["tumor_detected"]:
        return ([("Lesion", "No mass lesion is identified by the automated segmentation. No abnormal enhancing, "
                            "necrotic or edematous tissue above the detection limit (0.1 cm³).")],
                ["No brain tumor detected by automated analysis.",
                 "Radiologist review of the images is recommended to confirm this result."])
    v, d, sh, ex = r["volumes_cm3"], r["max_diameter_mm"], r["shape_whole_tumor"], r["explainability"]
    loc = r.get("location") or {}
    has_loc = loc.get("hemisphere") not in (None, "unavailable")
    findings = []

    # location
    if has_loc:
        side = {"Left": "the left cerebral hemisphere", "Right": "the right cerebral hemisphere",
                "Bilateral": "both cerebral hemispheres, crossing the midline"}[loc["hemisphere"]]
        others = sorted([(p, k) for k, p in loc["lobe_involvement_pct"].items() if k != loc["primary_lobe"]],
                        reverse=True)
        ext = (" with extension into " + join_and([f"{region_name(k)} ({p:.0f}%)" for p, k in others])) if others else ""
        c = loc["centroid_mni_mm"]
        findings.append(("Location",
                         f"A mass lesion is identified in {side}, centred in {region_name(loc['primary_lobe'])}{ext}. "
                         f"The lesion centre lies at MNI coordinates ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f}) mm."))
    else:
        findings.append(("Location", "A mass lesion is identified (anatomical localisation not available)."))

    # size
    findings.append(("Size",
                     f"The total abnormal region (tumor and surrounding edema) measures {v['whole_tumor']:.1f} cm³ "
                     f"with a maximum dimension of {d['WT']:.0f} mm. The tumor core measures {v['tumor_core']:.1f} cm³ "
                     f"(maximum dimension {d['TC']:.0f} mm)."))

    # composition
    if v["enhancing_tumor"] >= 0.1:
        comp = (f"An enhancing component of {v['enhancing_tumor']:.1f} cm³ "
                f"({100 * v['enhancing_tumor'] / v['whole_tumor']:.0f}% of the lesion, maximum dimension "
                f"{d['ET']:.0f} mm) is present, with a necrotic/non-enhancing core of {v['necrotic_core']:.1f} cm³.")
    else:
        comp = (f"No enhancing component is identified. The non-enhancing tumor core measures "
                f"{v['necrotic_core']:.1f} cm³.")
    findings.append(("Composition",
                     comp + f" Peritumoral edema (T2/FLAIR hyperintensity) measures {v['edema']:.1f} cm³ "
                            f"({100 * v['edema'] / v['whole_tumor']:.0f}% of the lesion)."))

    # morphology
    shape = ("irregular" if sh["sphericity"] < 0.6 else "moderately regular" if sh["sphericity"] < 0.8
             else "compact, near-spherical")
    el = f", elongation {sh['elongation']:.1f}" if sh.get("elongation") else ""
    findings.append(("Morphology", f"The lesion has {shape} margins (sphericity {sh['sphericity']:.2f}{el})."))

    # impression
    if has_loc and loc["hemisphere"] != "Bilateral":
        where = f" in the {loc['hemisphere'].lower()} {region_name(loc['primary_lobe']).replace('the ', '')}"
    elif has_loc:
        where = f" in {region_name(loc['primary_lobe'])}, crossing the midline"
    else:
        where = " (location not available)"
    parts = [f"enhancing component {v['enhancing_tumor']:.1f} cm³" if v["enhancing_tumor"] >= 0.1
             else "no enhancing component",
             f"necrotic/non-enhancing core {v['necrotic_core']:.1f} cm³",
             f"peritumoral edema {v['edema']:.1f} cm³"]
    impression = [f"Mass lesion{where}, total volume {v['whole_tumor']:.1f} cm³, maximum dimension "
                  f"{d['WT']:.0f} mm; " + ", ".join(parts) + "."]
    if ex["assessment"] == "consistent":
        impression.append(f"Automated analysis is consistent: {ex['attention_inside_tumor_pct']:.0f}% of the model "
                          f"attention (Grad-CAM) lies within the segmented lesion.")
    else:
        impression.append(f"Low analysis reliability: only {ex['attention_inside_tumor_pct']:.0f}% of the model "
                          f"attention lies within the segmented lesion. Manual review of the segmentation is advised.")
    impression.append("Findings are generated automatically and must be verified by a radiologist and correlated "
                      "with the clinical history.")
    return findings, impression


def report_text(r):
    """Plain-text version (findings + impression) for JSON export and the processing log."""
    findings, impression = report_sections(r)
    return ("FINDINGS: " + " ".join(t for _, t in findings) + " IMPRESSION: "
            + " ".join(f"({i}) {t}" for i, t in enumerate(impression, 1)))


def build_report(name, meas, location, reliability, cam_slice, tta, pp_info, spacing):
    wt, tc, et = (meas[r]["volume_cm3"] for r in ["WT", "TC", "ET"])
    detected = wt * 1000 >= MIN_TUMOR_VOXELS
    rep = {
        "patient": name,
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "study": {"examination": "MRI brain (T1, T1ce, T2, FLAIR)",
                  "voxel_size_mm": [round(float(s), 2) for s in spacing]},
        "tumor_detected": bool(detected),
        "volumes_cm3": {"whole_tumor": round(wt, 2), "tumor_core": round(tc, 2), "enhancing_tumor": round(et, 2),
                        "necrotic_core": round(max(tc - et, 0), 2), "edema": round(max(wt - tc, 0), 2)},
        "max_diameter_mm": {r: round(meas[r]["max_diameter_mm"], 1) for r in REGIONS},
        "shape_whole_tumor": {k: (round(meas["WT"][k], 2) if meas["WT"][k] == meas["WT"][k] else None)
                              for k in ["surface_cm2", "sphericity", "elongation"]},
        "location": location,
        "explainability": {"method": "Grad-CAM (decoder level 3, 40x48)", "slice": int(cam_slice),
                           "attention_inside_tumor_pct": round(reliability, 1),
                           "assessment": "consistent" if reliability >= RELIABILITY_THRESHOLD else "check manually"},
        "model": {"name": "2.5D Multi-Slice U-Net (3 slices x 4 sequences)",
                  "test_time_augmentation": "4 flips" if tta else "off",
                  "postprocessing": f"blobs < {MIN_BLOB_VOXELS} voxels removed ({pp_info['blobs']} removed); "
                                    f"enhancing tumor < {MIN_ET_VOXELS} voxels relabelled"
                                    + (f" ({pp_info['et']} voxels relabelled)" if pp_info["et"] else "")},
    }
    if not rep["shape_whole_tumor"]["sphericity"]:
        rep["shape_whole_tumor"]["sphericity"] = 0.0
    findings, impression = report_sections(rep)
    rep["findings"] = {k: t for k, t in findings}
    rep["impression"] = impression
    rep["summary"] = report_text(rep)
    return rep


def make_pdf(rep, img_seg, img_cams, img_loc):
    """Two-page A4 report in the layout of a radiology report (page 1: report, page 2: key images and details)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    navy, grey, line = "#1F3B5C", "#555555", "#9AA7B4"
    L, R = 0.07, 0.93
    buf = io.BytesIO()

    def new_page(title, sub):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patches.append(Rectangle((0, 0.935), 1, 0.065, transform=fig.transFigure, color=navy, zorder=0))
        fig.text(L, 0.968, title, fontsize=15, weight="bold", color="white", va="center")
        fig.text(L, 0.947, sub, fontsize=8.5, color="#D5DEE8", va="center")
        fig.text(R, 0.968, "RESEARCH PROTOTYPE", fontsize=8.5, weight="bold", color="white", va="center", ha="right")
        fig.text(R, 0.947, "not for clinical diagnosis", fontsize=8, color="#D5DEE8", va="center", ha="right")
        return fig

    def footer(fig, page):
        fig.add_artist(plt.Line2D([L, R], [0.035, 0.035], color=line, lw=0.6, transform=fig.transFigure))
        fig.text(L, 0.022, f"Patient ID: {rep['patient']}   ·   Report generated {rep['generated']}   ·   "
                           "Automated analysis with a 2.5D Multi-Slice U-Net", fontsize=7, color=grey)
        fig.text(R, 0.022, f"Page {page} of 2", fontsize=7, color=grey, ha="right")

    class Cursor:
        def __init__(self, fig, y):
            self.fig, self.y = fig, y
            fig.canvas.draw()
            self.r = fig.canvas.get_renderer()

        def height(self, t):
            return t.get_window_extent(self.r).height / self.fig.bbox.height

        def heading(self, text, gap=0.013):
            self.y -= gap
            self.fig.text(L, self.y, text.upper(), fontsize=9.2, weight="bold", color=navy, va="top")
            self.y -= 0.0145
            self.fig.add_artist(plt.Line2D([L, R], [self.y, self.y], color=line, lw=0.6,
                                           transform=self.fig.transFigure))
            self.y -= 0.006

        def para(self, text, label=None, width=112, size=8.8):
            x = L
            if label:
                self.fig.text(x, self.y, label, fontsize=size, weight="bold", va="top")
                x, width = x + 0.13, 95
            t = self.fig.text(x, self.y, textwrap.fill(text, width), fontsize=size, va="top", linespacing=1.35)
            self.y -= self.height(t) + 0.005

        def table(self, rows, cols, widths):
            h = 0.019 * (len(rows) + 1)
            ax = self.fig.add_axes([L, self.y - h, R - L, h]); ax.axis("off")
            t = ax.table(cellText=rows, colLabels=cols, loc="upper left", cellLoc="left", colWidths=widths)
            t.auto_set_font_size(False); t.set_fontsize(8.2); t.scale(1, 1.18)
            for (r_, _), cell in t.get_celld().items():
                cell.set_edgecolor("#C3CCD5"); cell.set_linewidth(0.5)
                if r_ == 0:
                    cell.set_facecolor("#E9EEF4"); cell.set_text_props(weight="bold")
            self.y -= h + 0.012

    findings, impression = report_sections(rep)
    v, d = rep["volumes_cm3"], rep["max_diameter_mm"]
    study = rep.get("study", {})
    vs = study.get("voxel_size_mm")
    with PdfPages(buf) as pdf:
        # ---------------- page 1: report ----------------
        fig = new_page("MRI BRAIN — TUMOR ANALYSIS REPORT", "Automated segmentation, volumetry, localisation and "
                                                             "explainability")
        # patient / study block (blank fields are filled in by hand)
        fig.patches.append(Rectangle((L, 0.835), R - L, 0.085, transform=fig.transFigure, facecolor="#F3F6F9",
                                     edgecolor=line, lw=0.6, zorder=0))
        fields = [("Patient ID", rep["patient"]), ("Report date", rep["generated"]),
                  ("Patient name", "______________________"), ("Age / Sex", "__________"),
                  ("Referring physician", "______________________"), ("Examination",
                                                                       study.get("examination", "MRI brain"))]
        for i, (k, val) in enumerate(fields):
            x = L + 0.015 + (i % 2) * 0.44
            yy = 0.905 - (i // 2) * 0.024
            fig.text(x, yy, k + ":", fontsize=8.5, weight="bold", va="center")
            fig.text(x + (0.165 if i % 2 == 0 else 0.105), yy, val, fontsize=8.5, va="center")
        c = Cursor(fig, 0.83)

        c.heading("Clinical indication")
        c.para("Brain tumor evaluation: automated segmentation of tumor sub-regions, volumetry and localisation.")
        c.heading("Technique")
        c.para("Multiparametric MRI of the brain with T1-weighted, contrast-enhanced T1-weighted (T1ce), "
               "T2-weighted and FLAIR sequences (co-registered, skull-stripped"
               + (f", voxel size {vs[0]:.1f} × {vs[1]:.1f} × {vs[2]:.1f} mm" if vs else "") + "). "
               "Automated 3D segmentation with a 2.5D Multi-Slice U-Net; volumes measured in patient space; "
               "localisation by affine registration to the MNI152 template and the Harvard–Oxford atlas.")
        c.heading("Comparison")
        c.para("No prior examination available.")

        c.heading("Findings")
        for label, text in findings:
            c.para(text, label=label)
        if rep["tumor_detected"]:
            c.y -= 0.004
            c.table([["Total lesion (whole tumor)", f"{v['whole_tumor']:.2f}", f"{d['WT']:.0f}"],
                     ["Tumor core", f"{v['tumor_core']:.2f}", f"{d['TC']:.0f}"],
                     ["Enhancing component", f"{v['enhancing_tumor']:.2f}", f"{d['ET']:.0f}" if d["ET"] else "—"],
                     ["Necrotic / non-enhancing core", f"{v['necrotic_core']:.2f}", "—"],
                     ["Peritumoral edema", f"{v['edema']:.2f}", "—"]],
                    ["Volumetric measurements", "Volume (cm³)", "Max. dimension (mm)"], [0.52, 0.24, 0.24])

        c.heading("Impression")
        for i, item in enumerate(impression, 1):
            c.fig.text(L, c.y, f"{i}.", fontsize=9, weight="bold", va="top")
            t = c.fig.text(L + 0.03, c.y, textwrap.fill(item, 104), fontsize=9, weight="bold" if i == 1 else "normal",
                           va="top", linespacing=1.35)
            c.y -= c.height(t) + 0.006

        # sign-off
        ys = 0.058
        fig.add_artist(plt.Line2D([L, R], [ys + 0.032, ys + 0.032], color=line, lw=0.6, transform=fig.transFigure))
        fig.text(L, ys + 0.017, "Prepared by: automated analysis system (preliminary report, not verified)",
                 fontsize=8.5, color=grey)
        fig.text(L, ys - 0.007, "Verified by (radiologist): ______________________     Signature: ______________"
                                "     Date: ____________", fontsize=8.5)
        footer(fig, 1)
        pdf.savefig(fig); plt.close(fig)

        # ---------------- page 2: key images and analysis details ----------------
        fig = new_page("KEY IMAGES AND ANALYSIS DETAILS", f"Patient ID: {rep['patient']}")
        panels = [(img_seg, "Fig. 1  Segmentation, slice with the largest lesion")] + \
                 [(im, f"Fig. {i + 2}  Grad-CAM, {REGIONS[r][0].lower()}") for i, (r, im) in enumerate(img_cams)]
        w, h, gx = 0.27, 0.19, 0.035
        for i, (im, title) in enumerate(panels[:4]):
            ax = fig.add_axes([L + (i % 3) * (w + gx) if i < 3 else L, 0.715 if i < 3 else 0.495, w, h])
            ax.imshow(im); ax.axis("off")
            ax.set_title(title, fontsize=7.5, loc="left")
        if img_loc is not None:
            ax = fig.add_axes([L + w + gx, 0.495, w, h])
            ax.imshow(img_loc); ax.axis("off")
            ax.set_title("Fig. 5  Lesion (red) on the MNI152 template", fontsize=7.5, loc="left")
        fig.text(L + 2 * (w + gx), 0.665, textwrap.fill(
            "Segmentation colours: red = necrotic / non-enhancing core, yellow = peritumoral edema, green = enhancing "
            "component. Grad-CAM: red = image regions the model relied on most.", 34),
            fontsize=7.5, color=grey, va="top", linespacing=1.4)
        c = Cursor(fig, 0.475)
        loc = rep.get("location") or {}
        if loc.get("hemisphere") not in (None, "unavailable"):
            c.heading("Anatomical localisation (approximate, atlas-based)")
            c.table([["Hemisphere", f"{loc['hemisphere']} (left {loc['left_pct']:.0f}% / right {loc['right_pct']:.0f}%)"],
                     ["Primary region", region_name(loc["primary_lobe"]).replace("the ", "").capitalize()],
                     ["Regional involvement", ", ".join(f"{k} {p:.0f}%" for k, p in sorted(
                         loc["lobe_involvement_pct"].items(), key=lambda kv: -kv[1]))],
                     ["Lesion centre (MNI, mm)", ", ".join(f"{x:.0f}" for x in loc["centroid_mni_mm"])]],
                    ["Item", "Result"], [0.32, 0.68])
        sh, ex, m = rep["shape_whole_tumor"], rep["explainability"], rep["model"]
        c.heading("Analysis details")
        c.table([["Shape of the lesion", f"surface {sh['surface_cm2']} cm², sphericity {sh['sphericity']}, "
                                         f"elongation {sh['elongation']}"],
                 ["Model attention (Grad-CAM)", f"{ex['attention_inside_tumor_pct']:.0f}% within the lesion "
                                                f"(slice {ex['slice']}): {ex['assessment']}"],
                 ["Segmentation model", m["name"]],
                 ["Test-time augmentation", m["test_time_augmentation"]],
                 ["Post-processing", textwrap.shorten(m["postprocessing"].replace(" voxels", ""), 80)]],
                ["Item", "Value"], [0.32, 0.68])
        c.heading("Disclaimer")
        c.para("This report was generated automatically by a research prototype developed as an academic project. "
               "It has not been clinically validated and must not be used for diagnosis or treatment decisions "
               "without review by a qualified radiologist.", size=8)
        footer(fig, 2)
        pdf.savefig(fig); plt.close(fig)
    return buf.getvalue()


# =============================================================================================
# 2. Display helpers
# =============================================================================================
def to_display(slice2d):
    s = np.flipud(np.asarray(slice2d, np.float32).T)
    brain = s[s != 0]
    lo, hi = (np.percentile(brain, 1), np.percentile(brain, 99)) if brain.size else (0, 1)
    g = np.clip((s - lo) / (hi - lo + 1e-8), 0, 1)
    return (np.stack([g] * 3, -1) * 255).astype(np.uint8)


def overlay(rgb, mask2d, alpha, colors=None):
    m = np.flipud(mask2d.T)
    out = rgb.astype(np.float32).copy()
    for lab, col in (colors or COLORS).items():
        sel = m == lab
        out[sel] = (1 - alpha) * out[sel] + alpha * np.array(col, dtype=np.float32)
    return out.astype(np.uint8)


def heat_overlay(rgb, cam2d, alpha=0.55):
    """Grad-CAM (0-1) drawn as a jet heatmap over the MRI; near-zero values stay transparent."""
    import matplotlib
    c = np.flipud(np.asarray(cam2d).T)
    heat = matplotlib.colormaps["jet"](c)[..., :3] * 255
    a = (alpha * np.clip(c / 0.15, 0, 1))[..., None]
    return ((1 - a) * rgb + a * heat).astype(np.uint8)


def upscale(rgb, f=2):
    return np.repeat(np.repeat(rgb, f, axis=0), f, axis=1)


# =============================================================================================
# 3. Streamlit application
# =============================================================================================
def main():
    import nibabel as nib
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import streamlit as st

    st.set_page_config(page_title="Brain Tumor Segmentation | 2.5D U-Net", layout="wide",
                       initial_sidebar_state="expanded")
    MODEL_PATH = Path(__file__).parent / "best_model.pth"

    st.markdown("""
<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], .stDeployButton, #MainMenu, footer { display: none !important; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1350px; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
.app-title { font-size: 1.75rem; font-weight: 700; margin: 0; letter-spacing: -0.01em; }
.app-sub   { font-size: 0.95rem; opacity: 0.72; margin: 0.15rem 0 0.2rem 0; }
.app-rule  { border: none; border-top: 1px solid rgba(128,128,128,0.25); margin: 0.9rem 0 1.2rem 0; }
.section   { font-size: 1.15rem; font-weight: 650; margin: 1.4rem 0 0.6rem 0; }
.card { border: 1px solid rgba(128,128,128,0.28); border-radius: 8px; padding: 0.85rem 1rem; height: 100%; }
.card .label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; opacity: 0.65; }
.card .value { font-size: 1.3rem; font-weight: 650; margin-top: 0.15rem; }
.card .note  { font-size: 0.82rem; opacity: 0.7; margin-top: 0.1rem; }
.card.pos { border-left: 5px solid #c0392b; } .card.neg { border-left: 5px solid #1e8449; }
.card.warn { border-left: 5px solid #d68910; }
.summary { border: 1px solid rgba(128,128,128,0.28); border-radius: 8px; padding: 1rem 1.2rem; line-height: 1.6;
           background: rgba(31,78,121,0.05); }
.summary p { margin: 0 0 0.45rem 0; }
.summary ol { margin: 0.2rem 0 0 1.1rem; padding: 0; }
.summary li { margin-bottom: 0.3rem; }
.rr-head { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.4rem;
           border-bottom: 1px solid rgba(128,128,128,0.35); padding-bottom: 0.45rem; margin-bottom: 0.5rem; }
.rr-head span { opacity: 0.7; font-size: 0.9rem; }
.rr-h { font-size: 0.8rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; opacity: 0.75;
        margin: 0.7rem 0 0.3rem 0; }
.legend span.sw { display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin-right: 6px;
                  vertical-align: -1px; }
.legend div { font-size: 0.88rem; margin: 0.15rem 0; }
.filetable { width: 100%; font-size: 0.85rem; border-collapse: collapse; }
.filetable td { padding: 3px 4px; border-bottom: 1px solid rgba(128,128,128,0.18); }
.ok { color: #1e8449; font-weight: 600; } .miss { color: #c0392b; font-weight: 600; } .opt { opacity: 0.6; }
</style>""", unsafe_allow_html=True)

    # ---------------- model ----------------
    class DoubleConv(nn.Sequential):
        def __init__(self, cin, cout):
            super().__init__(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self, in_ch=12, n_classes=4, base=32):
            super().__init__()
            c = [base, base * 2, base * 4, base * 8, base * 16]
            self.enc1, self.enc2 = DoubleConv(in_ch, c[0]), DoubleConv(c[0], c[1])
            self.enc3, self.enc4 = DoubleConv(c[1], c[2]), DoubleConv(c[2], c[3])
            self.bottleneck = DoubleConv(c[3], c[4])
            self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2); self.dec4 = DoubleConv(c[3] * 2, c[3])
            self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2); self.dec3 = DoubleConv(c[2] * 2, c[2])
            self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2); self.dec2 = DoubleConv(c[1] * 2, c[1])
            self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2); self.dec1 = DoubleConv(c[0] * 2, c[0])
            self.head = nn.Conv2d(c[0], n_classes, 1)

        def forward(self, x):
            e1 = self.enc1(x); e2 = self.enc2(F.max_pool2d(e1, 2))
            e3 = self.enc3(F.max_pool2d(e2, 2)); e4 = self.enc4(F.max_pool2d(e3, 2))
            b = self.bottleneck(F.max_pool2d(e4, 2))
            d4 = self.dec4(torch.cat([self.up4(b), e4], 1)); d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], 1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
            return self.head(d1)

    @st.cache_resource
    def load_model():
        ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        model = UNet(ck["in_ch"], 4, ck["base"])
        model.load_state_dict(ck["model"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return model.to(device).eval(), ck, device

    @st.cache_resource(show_spinner="Loading the brain atlas (first run downloads it, ~30 MB)...")
    def load_atlas():
        """MNI template + Harvard-Oxford atlas, prepared for tumor localisation. Returns None if unavailable."""
        try:
            import SimpleITK as sitk
            from nilearn import datasets, image as nimg
            from scipy import ndimage
            mni = datasets.load_mni152_template(resolution=1)
            mask = datasets.load_mni152_brain_mask(resolution=1)
            ho_c = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm")
            ho_s = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm")
            cort = np.asarray(nimg.resample_to_img(ho_c.maps, mni, interpolation="nearest").dataobj).astype(int)
            sub = np.asarray(nimg.resample_to_img(ho_s.maps, mni, interpolation="nearest").dataobj).astype(int)

            def lobe_of(n):
                n = n.lower()
                if "insular" in n: return "Insula"
                if any(k in n for k in ["frontal", "precentral", "paracingulate", "subcallosal",
                                        "cingulate gyrus, anterior"]): return "Frontal"
                if any(k in n for k in ["temporal", "planum", "heschl", "parahippocampal"]): return "Temporal"
                if any(k in n for k in ["occipital", "calcarine", "cuneal", "lingual"]): return "Occipital"
                if any(k in n for k in ["parietal", "postcentral", "supramarginal", "angular", "precuneous",
                                        "cingulate gyrus, posterior"]): return "Parietal"
                return "Other"
            cort_lobe = np.array(["Other"] + [lobe_of(n) for n in ho_c.labels[1:]], dtype=object)
            deep_ids = [i for i, n in enumerate(ho_s.labels) if any(k in n.lower() for k in
                        ["thalamus", "caudate", "putamen", "pallidum", "hippocampus", "amygdala", "accumbens",
                         "brain-stem"])]
            _, nearest = ndimage.distance_transform_edt(cort == 0, return_indices=True)
            cort_filled = cort[tuple(nearest)]
            mni_arr = np.asarray(mni.dataobj, np.float32)
            mni_sitk = to_sitk(mni_arr * np.asarray(mask.dataobj), mni.affine)
            return dict(affine=mni.affine, arr=mni_arr, sitk=mni_sitk, cort_lobe=cort_lobe, cort_filled=cort_filled,
                        sub=sub, deep_ids=deep_ids)
        except Exception as e:                                           # no internet, missing package, ...
            return {"error": str(e)}

    def localise(t1, affine, wt_mask, atlas):
        """Affine registration of T1 to MNI, then hemisphere and lobe of the tumor. Returns (location, image)."""
        import SimpleITK as sitk
        moving = to_sitk(t1, affine)
        fixed = atlas["sitk"]
        init = sitk.CenteredTransformInitializer(fixed, moving, sitk.AffineTransform(3),
                                                 sitk.CenteredTransformInitializerFilter.MOMENTS)
        R = sitk.ImageRegistrationMethod()
        R.SetMetricAsMattesMutualInformation(50); R.SetMetricSamplingStrategy(R.RANDOM)
        R.SetMetricSamplingPercentage(0.1, seed=42); R.SetInterpolator(sitk.sitkLinear)
        R.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200); R.SetOptimizerScalesFromPhysicalShift()
        R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2, 1, 0])
        R.SetInitialTransform(init, inPlace=False)
        tx = R.Execute(fixed, moving)
        m = sitk.GetImageFromArray(np.ascontiguousarray(wt_mask.astype(np.uint8).transpose(2, 1, 0)))
        m.CopyInformation(moving)
        mm = sitk.GetArrayFromImage(sitk.Resample(m, fixed, tx, sitk.sitkNearestNeighbor, 0)).transpose(2, 1, 0) > 0
        idx = np.argwhere(mm)
        if len(idx) == 0:
            return {"hemisphere": "unavailable"}, None
        xyz = apply_affine(atlas["affine"], idx)
        left, right = 100 * (xyz[:, 0] < 0).mean(), 100 * (xyz[:, 0] > 0).mean()
        hemi = "Left" if left >= 80 else "Right" if right >= 80 else "Bilateral"
        i, j, k = idx.T
        deep = np.isin(atlas["sub"][i, j, k], atlas["deep_ids"])
        lobes = np.where(deep, "Deep", atlas["cort_lobe"][atlas["cort_filled"][i, j, k]])
        pct = {l: float(100 * (lobes == l).mean()) for l in LOBES}
        loc = {"hemisphere": hemi, "left_pct": round(left, 1), "right_pct": round(right, 1),
               "primary_lobe": max(pct, key=pct.get),
               "lobe_involvement_pct": {l: round(p, 1) for l, p in pct.items() if p >= 5},
               "centroid_mni_mm": [round(float(c), 1) for c in xyz.mean(0)],
               "registration": "affine (12 parameters) to MNI152, Harvard-Oxford atlas"}
        # picture: axial MNI slice through the tumor centre, tumor in red
        zc = int(idx[:, 2].mean())
        base = to_display(atlas["arr"][:, :, zc])
        img = overlay(base, mm[:, :, zc].astype(np.uint8), 0.6, {1: (220, 40, 40)})
        return loc, img

    def card(label, value, note="", cls=""):
        return (f'<div class="card {cls}"><div class="label">{label}</div><div class="value">{value}</div>'
                f'<div class="note">{note}</div></div>')

    def section(title):
        st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)

    def emit(log, kind, payload):
        log.append((kind, payload)); render_entry(kind, payload)

    def render_entry(kind, payload):
        if kind == "md":
            st.markdown(payload)
        elif kind == "latex":
            st.latex(payload)
        elif kind == "images":
            for col, (im, cap) in zip(st.columns(len(payload)), payload):
                col.image(im, caption=cap)
        elif kind == "chart":
            st.bar_chart(payload, height=160)

    def detect_modality(filename):
        m = re.search(r"(t1ce|t1|t2|flair|segm?)\.nii(\.gz)?$", filename.lower())
        if not m:
            return None
        return "seg" if m.group(1).startswith("seg") else m.group(1)

    def read_nifti(uploaded):
        suffix = ".nii.gz" if uploaded.name.lower().endswith(".gz") else ".nii"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / f"upload{suffix}"
            p.write_bytes(uploaded.getvalue())
            nii = nib.load(str(p))
            return np.asarray(nii.get_fdata(), dtype=np.float32), nii.affine, \
                np.array(nii.header.get_zooms()[:3], float)

    def to_nifti_bytes(mask, affine):
        out = mask.copy(); out[out == 3] = 4
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pred.nii.gz"
            nib.save(nib.Nifti1Image(out.astype(np.uint8), affine), str(p))
            return p.read_bytes()

    def dice(pred, gt, labels):
        p, g = np.isin(pred, labels), np.isin(gt, labels)
        s = p.sum() + g.sum()
        return 1.0 if s == 0 else float(2 * (p & g).sum() / s)

    def slice_input(x, z, device):
        i = np.clip(np.arange(z - 1, z + 2), 0, x.shape[1] - 1)
        return torch.from_numpy(np.ascontiguousarray(x[:, i].reshape(-1, *x.shape[2:]))).float()[None].to(device)

    def grad_cam(model, xin, classes):
        """Seg-Grad-CAM at decoder level 3: explains the score of `classes` over the pixels predicted as them."""
        store = {}

        def hook(m, i, o):
            store["A"] = o
            o.register_hook(lambda g: store.__setitem__("G", g))
        h = model.dec3.register_forward_hook(hook)
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(xin)
            pred = logits.argmax(1)[0]
            region = torch.isin(pred, torch.tensor(classes, device=xin.device))
            if region.sum() == 0:
                h.remove(); return np.zeros(pred.shape, np.float32)
            (logits[0, classes].sum(0) * region).sum().backward()
        h.remove()
        A, G = store["A"][0], store["G"][0]
        cam = F.relu((G.mean(dim=(1, 2))[:, None, None] * A).sum(0))
        cam = F.interpolate(cam[None, None], size=pred.shape, mode="bilinear", align_corners=False)[0, 0]
        cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
        brain = (xin[0, 1::3] != 0).any(0).cpu().numpy()        # centre slice z of the 4 sequences
        return cam * brain                                      # ignore padding artefacts outside the brain

    # ---------------- pipeline ----------------
    def run_pipeline(found, model, ck, device, use_tta, atlas):
        X0, X1, Y0, Y1 = ck["crop"]
        T0 = time.time()
        steps = []

        def step(title_running, fn):
            log = []
            with st.status(title_running, expanded=True) as s:
                title, out = fn(log)
                s.update(label=title + "  —  complete", state="complete", expanded=False)
            steps.append((title, log))
            return out

        # 1. read
        def s1(log):
            vols, affine, spacing = {}, None, None
            for m in MODALITIES:
                vols[m], aff, sp = read_nifti(found[m])
                if m == "flair":
                    affine, spacing = aff, sp
                emit(log, "md", f"{MOD_NAMES[m]} — `{found[m].name}` — {' × '.join(map(str, vols[m].shape))}")
            if len({v.shape for v in vols.values()}) != 1 or vols["flair"].shape[:2] != (240, 240):
                raise ValueError("This model expects BraTS-format volumes of 240 × 240 × 155 voxels.")
            mid = vols["flair"].shape[2] // 2
            emit(log, "md", f"Voxel size: {spacing[0]:.2f} × {spacing[1]:.2f} × {spacing[2]:.2f} mm")
            emit(log, "images", [(to_display(vols[m][:, :, mid]), f"{MOD_NAMES[m]}, slice {mid}") for m in MODALITIES])
            return "Step 1 of 10  ·  Read four MRI sequences", (vols, affine, spacing)
        vols, affine, spacing = step("Step 1 of 10  ·  Reading MRI sequences", s1)

        # 2. normalise
        def s2(log):
            emit(log, "md", "Z-score normalisation of each sequence, computed over brain voxels only:")
            emit(log, "latex", r"I_{norm} = \frac{I - \mu_{brain}}{\sigma_{brain}}")
            norm = []
            for m in MODALITIES:
                v = vols[m]; b = v[v > 0]; n = zscore_brain(v); nb = n[v > 0]; norm.append(n)
                emit(log, "md", f"{MOD_NAMES[m]}: mean {b.mean():.1f} → {nb.mean():.2f},  std {b.std():.1f} → {nb.std():.2f}")
            img = np.stack(norm)
            return "Step 2 of 10  ·  Normalised each sequence (mean 0, std 1)", (img, (img != 0).any(axis=0))
        img, brain = step("Step 2 of 10  ·  Intensity normalisation", s2)

        # 3. crop
        def s3(log):
            zs = np.where(brain.any(axis=(0, 1)))[0]; z0, z1 = int(zs.min()), int(zs.max()) + 1
            x = np.ascontiguousarray(img[:, X0:X1, Y0:Y1, z0:z1].transpose(0, 3, 1, 2))
            mid = (z0 + z1) // 2
            emit(log, "md", f"In-plane crop 240 × 240 → {X1 - X0} × {Y1 - Y0}; slices {z0}–{z1 - 1} contain brain "
                            f"({z1 - z0} of {brain.shape[2]}).")
            emit(log, "images", [(to_display(vols["flair"][:, :, mid]), "Original 240 × 240"),
                                 (to_display(vols["flair"][X0:X1, Y0:Y1, mid]), f"Cropped {X1 - X0} × {Y1 - Y0}")])
            return f"Step 3 of 10  ·  Cropped to {X1 - X0} × {Y1 - Y0}, {z1 - z0} brain slices", (x, z0, z1)
        x, z0, z1 = step("Step 3 of 10  ·  Cropping to the brain region", s3)
        Z = x.shape[1]

        # 4. segmentation (live)
        def s4(log):
            emit(log, "md", "For every axial slice *z*, the input is slices z−1, z, z+1 of all four sequences "
                            "(3 × 4 = **12 channels**). "
                            + ("Each slice is predicted 4 times (original and 3 flips) and the probabilities are "
                               "averaged (test-time augmentation)." if use_tta else "Test-time augmentation is off."))
            prog, info = st.progress(0.0), st.empty()
            phs = [c.empty() for c in st.columns(4)]
            chart = st.empty()
            bs = 16 if device.type == "cuda" else 8
            flips = TTA_FLIPS if use_tta else [()]
            preds, area, best_view, t = [], np.zeros(Z, int), None, time.time()
            with torch.no_grad():
                for s0 in range(0, Z, bs):
                    e = min(Z, s0 + bs)
                    xb = torch.cat([slice_input(x, z, device) for z in range(s0, e)])
                    acc = 0
                    for dims in flips:
                        xi = torch.flip(xb, dims) if dims else xb
                        with torch.autocast(device.type, enabled=device.type == "cuda"):
                            out = model(xi).float().softmax(1)
                        acc = acc + (torch.flip(out, dims) if dims else out)
                    pb = (acc / len(flips)).argmax(1).cpu().numpy().astype(np.uint8)
                    pb[~brain[X0:X1, Y0:Y1, z0 + s0:z0 + e].transpose(2, 0, 1)] = 0
                    preds.append(pb); area[s0:e] = (pb > 0).sum(axis=(1, 2))
                    j = int(np.argmax(area[s0:e])) if area[s0:e].max() > 0 else (e - s0) // 2
                    z = s0 + j
                    view = [(to_display(x[3, int(np.clip(z + dz, 0, Z - 1))]),
                             f"Input: FLAIR slice z{dz:+d}" if dz else "Input: FLAIR slice z") for dz in (-1, 0, 1)]
                    view.append((overlay(to_display(x[3, z]), pb[j], 0.5), f"Prediction, slice {z0 + z}"))
                    for ph, (im, cap) in zip(phs, view):
                        ph.image(im, caption=cap)
                    if best_view is None or area[z] >= best_view[0]:
                        best_view = (area[z], view)
                    info.markdown(f"Slices {s0}–{e - 1} of {Z}  ·  tumor in {int((area[:e] > 0).sum())} slices so far  ·  "
                                  f"{time.time() - t:.1f} s")
                    prog.progress(e / Z); chart.bar_chart(area[:e], height=160)
            log += [("md", f"Segmented {Z} slices in {time.time() - t:.1f} s. Slice with the largest tumor area:"),
                    ("images", best_view[1]), ("md", "Tumor area per slice (pixels):"), ("chart", area)]
            return f"Step 4 of 10  ·  Segmented {Z} slices{' with TTA' if use_tta else ''} in {time.time() - t:.0f} s", \
                np.concatenate(preds)
        pred_crop = step(f"Step 4 of 10  ·  2.5D U-Net segmentation of {Z} slices", s4)

        # 5. 3D reconstruction
        def s5(log):
            full = np.zeros(brain.shape, np.uint8)
            full[X0:X1, Y0:Y1, z0:z1] = pred_crop.transpose(1, 2, 0)
            full[~brain] = 0
            emit(log, "latex", r"M_{3D} = [\,M_1, M_2, \dots, M_{%d}\,]" % Z)
            emit(log, "md", f"The {Z} slice masks are stacked into the original 240 × 240 × {brain.shape[2]} grid.")
            return "Step 5 of 10  ·  3D mask reconstructed", full
        raw = step("Step 5 of 10  ·  3D reconstruction", s5)

        # 6. post-processing
        def s6(log):
            p1, n_blobs = remove_small_components(raw, MIN_BLOB_VOXELS)
            p2, n_et = relabel_small_et(p1, MIN_ET_VOXELS)
            emit(log, "md", f"Removed **{n_blobs}** isolated tumor blob(s) smaller than {MIN_BLOB_VOXELS} voxels "
                            f"({int((raw > 0).sum() - (p1 > 0).sum()):,} voxels).")
            emit(log, "md", (f"Enhancing tumor of only {n_et} voxels relabelled as core (< {MIN_ET_VOXELS})."
                             if n_et else f"Enhancing tumor kept (≥ {MIN_ET_VOXELS} voxels or none present)."))
            emit(log, "md", "Both thresholds were selected on 55 validation patients.")
            return "Step 6 of 10  ·  Post-processing", (p2, {"blobs": n_blobs, "et": n_et})
        pred, pp_info = step("Step 6 of 10  ·  Post-processing", s6)

        # 7. measurements
        def s7(log):
            meas = {r: measure_region(np.isin(pred, labs), spacing) for r, (_, labs) in REGIONS.items()}
            for r, (nm, _) in REGIONS.items():
                d = meas[r]
                emit(log, "md", f"**{nm}**: {d['volume_cm3']:.2f} cm³ · max. diameter {d['max_diameter_mm']:.1f} mm · "
                                f"surface {d['surface_cm2']:.1f} cm²")
            emit(log, "latex", r"V_{cm^3}=\frac{N_{voxels}\,s_x s_y s_z}{1000},\qquad D_{max}=\max_{i,j}\|p_i-p_j\|_2")
            return "Step 7 of 10  ·  Measured volume, diameter and shape", meas
        meas = step("Step 7 of 10  ·  Quantitative analysis", s7)

        # 8. location
        def s8(log):
            wt = np.isin(pred, REGIONS["WT"][1])
            if not wt.any():
                emit(log, "md", "No tumor — location not computed.")
                return "Step 8 of 10  ·  Location skipped (no tumor)", ({"hemisphere": "unavailable"}, None)
            if atlas is None or "error" in atlas:
                emit(log, "md", "Brain atlas unavailable (needs `nilearn`, `SimpleITK` and internet on first run): "
                                f"{(atlas or {}).get('error', 'disabled')}")
                return "Step 8 of 10  ·  Location unavailable", ({"hemisphere": "unavailable"}, None)
            t = time.time()
            try:
                loc, im = localise(vols["t1"], affine, wt, atlas)
            except Exception as e:
                emit(log, "md", f"Registration failed: `{type(e).__name__}: {e}`")
                return "Step 8 of 10  ·  Location unavailable (registration error)", ({"hemisphere": "unavailable"}, None)
            emit(log, "md", f"T1 aligned to the MNI152 brain template (affine, 12 parameters) in {time.time() - t:.0f} s; "
                            f"tumor mapped onto the Harvard-Oxford atlas.")
            if im is not None:
                emit(log, "images", [(upscale(im), "Tumor (red) in MNI space")])
            emit(log, "md", f"Hemisphere: **{loc['hemisphere']}** · primary region: **{loc['primary_lobe']}**")
            return f"Step 8 of 10  ·  Location: {loc['hemisphere']}, {loc['primary_lobe']}", (loc, im)
        location, loc_img = step("Step 8 of 10  ·  Anatomical location", s8)

        # 9. Grad-CAM
        def s9(log):
            wt = np.isin(pred, REGIONS["WT"][1])
            zf = int(np.argmax(wt.sum(axis=(0, 1)))) if wt.any() else (z0 + z1) // 2
            zc = int(np.clip(zf - z0, 0, Z - 1))
            xin = slice_input(x, zc, device)
            cams = {r: grad_cam(model, xin, labs) for r, (_, labs) in REGIONS.items()}
            tum = wt[X0:X1, Y0:Y1, zf]
            rel = float(100 * cams["WT"][tum].sum() / cams["WT"].sum()) if cams["WT"].sum() > 0 else 0.0
            base = to_display(x[3, zc])
            emit(log, "images", [(upscale(heat_overlay(base, cams[r])), f"Grad-CAM {r}") for r in REGIONS])
            emit(log, "md", f"{rel:.0f}% of the whole-tumor attention lies inside the predicted tumor "
                            f"(≥ {RELIABILITY_THRESHOLD}% = consistent).")
            return f"Step 9 of 10  ·  Grad-CAM: {rel:.0f}% attention inside the tumor", (zf, cams, rel)
        cam_slice, cams, reliability = step("Step 9 of 10  ·  Explainability (Grad-CAM)", s9)

        # 10. report
        def s10(log):
            name = re.sub(r"_flair\.nii(\.gz)?$", "", found["flair"].name, flags=re.I)
            rep = build_report(name, meas, location, reliability, cam_slice, use_tta, pp_info, spacing)
            findings, impression = report_sections(rep)
            emit(log, "md", "**Findings**  \n" + "  \n".join(f"*{k}:* {t}" for k, t in findings))
            emit(log, "md", "**Impression**  \n" + "  \n".join(f"{i}. {t}" for i, t in enumerate(impression, 1)))
            return "Step 10 of 10  ·  Radiology-style report generated", rep
        rep = step("Step 10 of 10  ·  Clinical report", s10)

        return dict(vols=vols, affine=affine, spacing=spacing, x=x, z0=z0, pred=pred, raw=raw, meas=meas,
                    location=location, loc_img=loc_img, cam_slice=cam_slice, cams=cams, reliability=reliability,
                    report=rep, steps=steps, secs=time.time() - T0, name=rep["patient"])

    # ---------------- page ----------------
    st.markdown('<p class="app-title">Brain Tumor Segmentation with Clinical Explanation</p>'
                '<p class="app-sub">2.5D Multi-Slice U-Net  ·  Multimodal MRI (T1, T1ce, T2, FLAIR)  ·  BraTS 2020</p>'
                '<hr class="app-rule">', unsafe_allow_html=True)
    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH.name}. Place the trained model next to app.py.")
        st.stop()
    model, ck, device = load_model()
    X0, X1, Y0, Y1 = ck["crop"]

    with st.sidebar:
        st.markdown("### Patient data")
        files = st.file_uploader("Upload NIfTI files (.nii / .nii.gz)", type=["nii", "gz"], accept_multiple_files=True,
                                 help="BraTS naming: <case>_t1, _t1ce, _t2, _flair and optionally _seg.")
        found = {}
        for f in files or []:
            mod = detect_modality(f.name)
            if mod:
                found[mod] = f
        rows = ""
        for mod in MODALITIES + ["seg"]:
            state = ('<span class="ok">Loaded</span>' if mod in found else
                     '<span class="opt">Optional</span>' if mod == "seg" else '<span class="miss">Missing</span>')
            rows += f"<tr><td>{MOD_NAMES[mod]}</td><td style='text-align:right'>{state}</td></tr>"
        st.markdown(f'<table class="filetable">{rows}</table>', unsafe_allow_html=True)
        st.markdown("")
        use_tta = st.toggle("Test-time augmentation (4 flips)", value=True,
                            help="More accurate, about 4× slower on a CPU.")
        use_loc = st.toggle("Anatomical location (atlas)", value=True,
                            help="Aligns the scan to a standard brain; needs nilearn and SimpleITK.")
        missing = [m for m in MODALITIES if m not in found]
        run = st.button("Run analysis", type="primary", use_container_width=True, disabled=bool(missing))

        st.markdown("### Model")
        vd = ck.get("val_dice", {})
        st.markdown(
            f"2D U-Net, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters  \n"
            f"Input: 3 adjacent slices × 4 sequences = {ck['in_ch']} channels  \n"
            f"Checkpoint: epoch {ck.get('epoch', '-')}  \n"
            + (f"Validation 3D Dice: WT {float(vd['WT']):.3f} · TC {float(vd['TC']):.3f} · ET {float(vd['ET']):.3f}  \n"
               if vd else "")
            + f"Post-processing: blobs < {MIN_BLOB_VOXELS}, ET < {MIN_ET_VOXELS} voxels  \n"
            + f"Device: {device.type.upper()}")
        st.markdown("### Legend")
        st.markdown('<div class="legend">' + "".join(
            f'<div><span class="sw" style="background:rgb{COLORS[l]}"></span>{n}</div>' for l, n in LABELS.items())
            + "</div>", unsafe_allow_html=True)

    key = (use_tta,) + tuple(sorted((m, f.name, f.size) for m, f in found.items()))

    if run:
        section("Processing")
        atlas = load_atlas() if use_loc else None
        try:
            out = run_pipeline(found, model, ck, device, use_tta, atlas)
        except ValueError as e:
            st.error(str(e)); st.stop()
        gt = None
        if "seg" in found:
            gt = read_nifti(found["seg"])[0].astype(np.uint8); gt[gt == 4] = 3
        out.update(key=key, gt=gt, cam_cache={})
        st.session_state["result"] = out
        st.rerun()

    res = st.session_state.get("result")
    if not res or res["key"] != key:
        st.markdown("""
**How to use**
1. Upload the T1, T1ce, T2 and FLAIR scans of one patient in the sidebar. The ground-truth segmentation is optional and enables an accuracy check.
2. Click **Run analysis**. Each of the ten processing stages is shown as it runs.
3. All stages stay on the page after processing. Review the radiology report, the measurements, the location and the Grad-CAM explanation, and download the report.

**Method**
- Each axial slice is segmented together with its two neighbouring slices (2.5D input, 12 channels); the slice predictions are stacked into a 3D segmentation of necrotic/non-enhancing core, edema and enhancing tumor.
- The 3D mask is measured (volume, diameter, shape), mapped to a standard brain atlas (hemisphere, lobe), explained with Grad-CAM and summarised in a structured report.
""")
        st.stop()

    # ---------------- results ----------------
    pred, gt, vols, rep = res["pred"], res["gt"], res["vols"], res["report"]
    area = (pred > 0).sum(axis=(0, 1))
    detected = rep["tumor_detected"]
    v, loc = rep["volumes_cm3"], res["location"]

    section(f"Processing stages  ·  completed in {res['secs']:.0f} s")
    st.caption("Every stage of the last run is kept here. Open a stage to see its intermediate results.")
    for title, log in res["steps"]:
        with st.expander(f"{title}  —  complete", expanded=False):
            for kind, payload in log:
                render_entry(kind, payload)

    section(f"Result  ·  {res['name']}")
    c = st.columns(4)
    c[0].markdown(card("Finding", "Tumor detected" if detected else "No tumor detected",
                       f"Processed in {res['secs']:.0f} s", "pos" if detected else "neg"), unsafe_allow_html=True)
    if loc.get("hemisphere") not in (None, "unavailable"):
        c[1].markdown(card("Location", f"{loc['hemisphere']} · {loc['primary_lobe']}",
                           "approximate, atlas-based"), unsafe_allow_html=True)
    else:
        c[1].markdown(card("Location", "—", "not available"), unsafe_allow_html=True)
    c[2].markdown(card("Whole tumor volume", f"{v['whole_tumor']:.1f} cm³",
                       f"max. diameter {rep['max_diameter_mm']['WT']:.0f} mm"), unsafe_allow_html=True)
    ex = rep["explainability"]
    c[3].markdown(card("Reliability (Grad-CAM)", f"{ex['attention_inside_tumor_pct']:.0f}% on tumor",
                       ex["assessment"], "neg" if ex["assessment"] == "consistent" else "warn"),
                  unsafe_allow_html=True)

    section("Radiology report")
    findings, impression = report_sections(rep)
    vs = rep["study"]["voxel_size_mm"]
    html = (f'<div class="summary"><div class="rr-head"><b>MRI BRAIN — TUMOR ANALYSIS REPORT</b>'
            f'<span>Patient ID: {rep["patient"]} · {rep["generated"]}</span></div>'
            f'<div class="rr-h">Technique</div><p>Multiparametric MRI of the brain (T1, T1ce, T2, FLAIR), '
            f'voxel size {vs[0]:.1f} × {vs[1]:.1f} × {vs[2]:.1f} mm. Automated 3D segmentation (2.5D Multi-Slice '
            f'U-Net), volumetry in patient space, atlas-based localisation (MNI152, Harvard–Oxford).</p>'
            f'<div class="rr-h">Findings</div>'
            + "".join(f"<p><b>{k}.</b> {t}</p>" for k, t in findings)
            + '<div class="rr-h">Impression</div><ol>'
            + "".join(f"<li>{'<b>' + t + '</b>' if i == 0 else t}</li>" for i, t in enumerate(impression))
            + "</ol></div>")
    st.markdown(html, unsafe_allow_html=True)

    if gt is not None:
        section("Agreement with ground truth (3D Dice)")
        c = st.columns(4)
        for col, (r, (rname, labs)) in zip(c, REGIONS.items()):
            col.markdown(card(f"{rname} ({r})", f"{dice(pred, gt, labs):.3f}", "after post-processing"),
                         unsafe_allow_html=True)
        c[3].markdown(card("Reference", "Ground truth", "Expert annotation (BraTS)"), unsafe_allow_html=True)

    tabs = st.tabs(["Slice viewer", "Measurements", "Location", "Explainability"])

    with tabs[0]:
        c1, c2, c3 = st.columns([2, 1, 1])
        z = c1.slider("Axial slice", 0, pred.shape[2] - 1, int(np.argmax(area)) if detected else pred.shape[2] // 2)
        mod = c2.selectbox("Background sequence", ["flair", "t1ce", "t2", "t1"], format_func=lambda m: MOD_NAMES[m])
        alpha = c3.slider("Overlay opacity", 0.0, 1.0, 0.45, 0.05)
        base = to_display(vols[mod][:, :, z])
        views = [(MOD_NAMES[mod], base), ("Segmentation (2.5D U-Net)", overlay(base, pred[:, :, z], alpha))]
        if gt is not None:
            views.append(("Ground truth", overlay(base, gt[:, :, z], alpha)))
        for col, (title, im) in zip(st.columns(len(views)), views):
            col.markdown(f"**{title}** · slice {z}")
            col.image(upscale(im))
        st.caption("Tumor area per slice")
        st.bar_chart(area, height=160)

    with tabs[1]:
        c = st.columns(5)
        for col, (lbl, val) in zip(c, [("Whole tumor", v["whole_tumor"]), ("Tumor core", v["tumor_core"]),
                                        ("Enhancing tumor", v["enhancing_tumor"]),
                                        ("Necrotic core (TC − ET)", v["necrotic_core"]), ("Edema (WT − TC)", v["edema"])]):
            col.markdown(card(lbl, f"{val:.2f} cm³"), unsafe_allow_html=True)
        st.markdown("")
        tbl = {r: {"Volume (cm³)": round(m_["volume_cm3"], 2), "Max. diameter (mm)": round(m_["max_diameter_mm"], 1),
                   "Surface (cm²)": round(m_["surface_cm2"], 1),
                   "Sphericity": None if m_["sphericity"] != m_["sphericity"] else round(m_["sphericity"], 2),
                   "Elongation": None if m_["elongation"] != m_["elongation"] else round(m_["elongation"], 2)}
               for r, m_ in res["meas"].items()}
        import pandas as pd
        st.dataframe(pd.DataFrame(tbl).T, use_container_width=True)
        st.caption("Sphericity: 1 = perfect sphere, lower = more irregular. Elongation: longest ÷ second-longest "
                   "principal axis (1 = round). Volumes are measured in the patient's own image space.")

    with tabs[2]:
        if loc.get("hemisphere") in (None, "unavailable"):
            st.info("Anatomical location is not available for this run.")
        else:
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown(card("Hemisphere", loc["hemisphere"],
                                 f"left {loc['left_pct']:.0f}% · right {loc['right_pct']:.0f}%"), unsafe_allow_html=True)
                st.markdown("")
                st.markdown(card("Primary region", region_name(loc["primary_lobe"]).replace("the ", "").capitalize(),
                                 "MNI centre: " + ", ".join(f"{c_:.0f}" for c_ in loc["centroid_mni_mm"]) + " mm"),
                            unsafe_allow_html=True)
                st.markdown("")
                st.bar_chart({k: loc["lobe_involvement_pct"].get(k, 0.0) for k in LOBES}, height=220)
                st.caption("% of the tumor in each region. Deep = basal ganglia, thalamus, hippocampus, amygdala, "
                           "brainstem. Location is approximate: the scan is aligned to a standard brain with an "
                           "affine transform and the tumor itself deforms the anatomy.")
            with c2:
                if res["loc_img"] is not None:
                    st.image(upscale(res["loc_img"]), caption="Tumor (red) on the MNI152 standard brain")

    with tabs[3]:
        st.markdown("Grad-CAM shows which image regions drove the model's prediction for a tumor region "
                    "(red = strongest evidence). It is computed from decoder level 3 of the U-Net.")
        c1, c2 = st.columns([2, 1])
        zc_def = int(np.clip(res["cam_slice"] - res["z0"], 0, res["x"].shape[1] - 1))
        zc = c1.slider("Slice (within the brain)", 0, res["x"].shape[1] - 1, zc_def, key="cam_z")
        reg = c2.selectbox("Region", list(REGIONS), format_func=lambda r: f"{REGIONS[r][0]} ({r})")
        ck_ = (zc, reg)
        if ck_ not in res["cam_cache"]:
            res["cam_cache"][ck_] = grad_cam(model, slice_input(res["x"], zc, device), REGIONS[reg][1])
        cam = res["cam_cache"][ck_]
        base = to_display(res["x"][3, zc])
        zf = zc + res["z0"]
        cols = st.columns(3)
        cols[0].image(upscale(base), caption=f"FLAIR, slice {zf}")
        cols[1].image(upscale(heat_overlay(base, cam)), caption=f"Grad-CAM {reg}")
        cols[2].image(upscale(overlay(base, pred[X0:X1, Y0:Y1, zf], 0.45)), caption="Segmentation")
        st.markdown(card("Reliability indicator",
                         f"{ex['attention_inside_tumor_pct']:.0f}% of attention inside the predicted tumor",
                         f"slice {ex['slice']} · {ex['assessment']} (threshold {RELIABILITY_THRESHOLD}%)",
                         "neg" if ex["assessment"] == "consistent" else "warn"), unsafe_allow_html=True)
        st.caption("On 56 test patients, results flagged 'check manually' had clearly lower Dice. Grad-CAM is an "
                   "interpretation aid, not proof of clinical reasoning.")

    section("Export")
    zf = res["cam_slice"]
    seg_img = overlay(to_display(vols["flair"][:, :, zf]), pred[:, :, zf], 0.45)
    zc = int(np.clip(zf - res["z0"], 0, res["x"].shape[1] - 1))
    cam_imgs = [(r, heat_overlay(to_display(res["x"][3, zc]), res["cams"][r])) for r in REGIONS]
    c = st.columns(3)
    if "pdf" not in res:
        res["pdf"] = make_pdf(rep, seg_img, cam_imgs, res["loc_img"])
    c[0].download_button("Download report (PDF)", data=res["pdf"],
                         file_name=f"{res['name']}_report.pdf", mime="application/pdf", use_container_width=True)
    c[1].download_button("Download report (JSON)", data=json.dumps(rep, indent=2),
                         file_name=f"{res['name']}_report.json", mime="application/json", use_container_width=True)
    c[2].download_button("Download 3D segmentation (NIfTI)", data=to_nifti_bytes(pred, res["affine"]),
                         file_name=f"{res['name']}_segmentation.nii.gz", mime="application/gzip",
                         use_container_width=True)
    st.caption("Exported labels follow the BraTS convention: 1 necrotic / non-enhancing core, 2 edema, 4 enhancing "
               "tumor. This tool is a research prototype and not intended for clinical diagnosis.")


if __name__ == "__main__":
    main()
