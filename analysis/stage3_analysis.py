# %% [markdown]
# # Stage 3: Inference, analysis, explainability and reports (2.5D U-Net, BraTS 2020)
#
# **Inputs (Add Input on Kaggle):** the BraTS 2020 dataset and the output of the Stage 2 notebook (`best_model.pth`). **Accelerator:** GPU.
#
# | Step | What it does |
# |---|---|
# | 1A–1E | Predict the 55 validation + 56 test patients; choose TTA and post-processing on validation only; final test Dice |
# | 2A | Volume, diameter, centroid, surface, sphericity, elongation; agreement with the expert masks |
# | 3A–3B | Affine registration to MNI152 + Harvard–Oxford atlas: hemisphere and lobe for all test patients |
# | 4A–4B | Grad-CAM at four layers, layer selection, good and failure cases |
# | 5A–5C | Structured JSON + text report per patient, Grad-CAM reliability flag, `phase2_results.zip` |

# %%
!pip install -q nibabel
from pathlib import Path
import random, time
import numpy as np, pandas as pd, nibabel as nib
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
MODALITIES = ["t1", "t1ce", "t2", "flair"]
REGIONS = {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}   # label 3 = BraTS enhancing tumor (4)

# ---------------- model (identical to training) ----------------
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class UNet(nn.Module):
    def __init__(self, in_ch=12, n_classes=4, base=32):
        super().__init__()
        c = [base, base*2, base*4, base*8, base*16]
        self.enc1, self.enc2 = DoubleConv(in_ch, c[0]), DoubleConv(c[0], c[1])
        self.enc3, self.enc4 = DoubleConv(c[1], c[2]), DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[4])
        self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2); self.dec4 = DoubleConv(c[3]*2, c[3])
        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2); self.dec3 = DoubleConv(c[2]*2, c[2])
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2); self.dec2 = DoubleConv(c[1]*2, c[1])
        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2); self.dec1 = DoubleConv(c[0]*2, c[0])
        self.head = nn.Conv2d(c[0], n_classes, 1)
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2)); e4 = self.enc4(F.max_pool2d(e3, 2))
        b = self.bottleneck(F.max_pool2d(e4, 2))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1)); d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)

MODEL_PATH = next(INPUT.rglob("best_model.pth"))
ck = torch.load(MODEL_PATH, map_location=device, weights_only=False)
model = UNet(ck["in_ch"], 4, ck["base"]).to(device)
model.load_state_dict(ck["model"]); model.eval()
X0, X1, Y0, Y1 = ck["crop"]

# ---------------- same patient split as training (seed 42) ----------------
train_dir = next(p.parent for p in INPUT.rglob("BraTS20_Training_001"))
cases = sorted(d.name for d in train_dir.iterdir() if d.is_dir() and d.name.startswith("BraTS20_Training_"))
random.Random(42).shuffle(cases)
test_cases = sorted(cases[258 + 55:])

# ---------------- helpers ----------------
def find_seg(p):
    f = p / f"{p.name}_seg.nii"
    return f if f.exists() else next(x for x in p.iterdir() if "seg" in x.name.lower())

def load_patient(case):
    """Raw MRI volumes (240x240x155), ground truth (labels 0-3), affine and voxel spacing."""
    p = train_dir / case
    nii = nib.load(p / f"{case}_flair.nii")
    vols = {m: nib.load(p / f"{case}_{m}.nii").get_fdata(dtype=np.float32) for m in MODALITIES}
    gt = np.asarray(nib.load(find_seg(p)).dataobj).astype(np.uint8); gt[gt == 4] = 3
    return vols, gt, nii.affine, np.array(nii.header.get_zooms()[:3], dtype=float)

def zscore_brain(v):
    out = np.zeros_like(v, dtype=np.float32); b = v > 0
    out[b] = (v[b] - v[b].mean()) / (v[b].std() + 1e-8)
    return out

@torch.no_grad()
def predict_patient(vols, return_probs=False):
    """Same pipeline as training: normalise, crop, 2.5D input per slice, predict, rebuild 3D (240x240x155)."""
    img = np.stack([zscore_brain(vols[m]) for m in MODALITIES])            # (4,240,240,155)
    brain = (img != 0).any(axis=0)
    zs = np.where(brain.any(axis=(0, 1)))[0]; z0, z1 = zs.min(), zs.max() + 1
    x = img[:, X0:X1, Y0:Y1, z0:z1].transpose(0, 3, 1, 2)                   # (4,Z,160,192)
    Z = x.shape[1]; probs = []
    for s in range(0, Z, 32):
        idx = [np.clip(np.arange(z - 1, z + 2), 0, Z - 1) for z in range(s, min(Z, s + 32))]
        xb = torch.from_numpy(np.stack([x[:, i].reshape(-1, *x.shape[2:]) for i in idx])).float().to(device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            probs.append(model(xb).float().softmax(1).cpu().numpy())
    probs = np.concatenate(probs)                                           # (Z,4,160,192)
    pred = np.zeros(brain.shape, np.uint8)
    pred[X0:X1, Y0:Y1, z0:z1] = probs.argmax(1).transpose(1, 2, 0)
    pred[~brain] = 0
    if return_probs:
        full = np.zeros((4,) + brain.shape, np.float32); full[0] = 1
        full[:, X0:X1, Y0:Y1, z0:z1] = probs.transpose(1, 2, 3, 0)
        return pred, full
    return pred

def dice3d(pred, gt):
    out = {}
    for r, labs in REGIONS.items():
        p, g = np.isin(pred, labs), np.isin(gt, labs); s = p.sum() + g.sum()
        out[r] = 1.0 if s == 0 else 2 * (p & g).sum() / s
    return out

print("Device:", device, "| model epoch:", ck["epoch"], "| crop:", ck["crop"])
print("Test patients:", len(test_cases), "| first:", test_cases[:3])

# ---------------- check: patient 004 should match test_results.csv (WT 0.951, TC 0.916, ET 0.893) ----------------
t0 = time.time()
vols, gt, affine, spacing = load_patient("BraTS20_Training_004")
pred = predict_patient(vols)
print(f"\nBraTS20_Training_004 | spacing {spacing} mm | {time.time()-t0:.1f}s")
print({k: round(v, 4) for k, v in dice3d(pred, gt).items()})

# %%
'''
Step 1A: Predict validation and test patients (about 10 minutes)

This predicts each patient once and keeps the masks in memory, 
so every later step reuses them without predicting again. It also saves the test predictions to disk for Parts 2–5.
'''
val_cases = sorted(cases[258:258 + 55])
(OUT / "preds").mkdir(exist_ok=True)

P, G, META = {}, {}, {}          # predictions, ground truth, (affine, spacing) per patient
t0 = time.time()
for i, case in enumerate(val_cases + test_cases, 1):
    vols, gt, affine, spacing = load_patient(case)
    pred = predict_patient(vols)
    P[case], G[case], META[case] = pred, gt, (affine, spacing)
    if case in test_cases:
        np.savez_compressed(OUT / "preds" / f"{case}.npz", pred=pred, gt=gt, affine=affine, spacing=spacing)
    if i % 10 == 0:
        print(f"{i}/{len(val_cases) + len(test_cases)} done ({time.time()-t0:.0f}s)", flush=True)

def mean_dice(cases_, preds):
    d = pd.DataFrame([dice3d(preds[c], G[c]) for c in cases_], index=cases_)
    return d

before_val, before_test = mean_dice(val_cases, P), mean_dice(test_cases, P)
print("\nValidation (55) before post-processing:", before_val.mean().round(4).to_dict())
print("Test (56) before post-processing:      ", before_test.mean().round(4).to_dict())

# %%
'''Step 1B: Choose thresholds on validation, then score the test set'''

from scipy import ndimage

print("Saved test predictions:", len(list((OUT / "preds").glob("*.npz"))), "(should be 56)")

STRUCT = np.ones((3, 3, 3), bool)        # 26-connectivity in 3D

def remove_small_components(pred, min_size):
    """Delete 3D tumor blobs smaller than min_size voxels (the largest blob is always kept)."""
    if min_size <= 0 or not pred.any():
        return pred
    lab, n = ndimage.label(pred > 0, structure=STRUCT)
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_size
    keep[1 + sizes.argmax()] = True
    out = pred.copy(); out[~keep[lab]] = 0
    return out

def relabel_small_et(pred, thr):
    """If total enhancing tumor < thr voxels, treat it as necrotic core (label 3 -> 1)."""
    if thr > 0 and 0 < (pred == 3).sum() < thr:
        pred = pred.copy(); pred[pred == 3] = 1
    return pred

def postprocess(pred, min_size, et_thr):
    return relabel_small_et(remove_small_components(pred, min_size), et_thr)

# ---- 1) choose the blob size on VALIDATION (mean of WT, TC, ET) ----
rows = []
for ms in [0, 100, 250, 500, 1000, 2000, 4000]:
    d = pd.DataFrame([dice3d(remove_small_components(P[c], ms), G[c]) for c in val_cases])
    rows.append({"min_size": ms, **d.mean().round(4).to_dict(), "mean": round(d.mean().mean(), 4)})
cc = pd.DataFrame(rows); print("Validation — remove small blobs:\n", cc.to_string(index=False))
best_ms = int(cc.loc[cc["mean"].idxmax(), "min_size"])

# ---- 2) choose the ET threshold on VALIDATION (ET Dice), with the chosen blob size ----
Pv = {c: remove_small_components(P[c], best_ms) for c in val_cases}
rows = []
for t in [0, 50, 100, 200, 300, 500, 750, 1000, 1500]:
    d = pd.DataFrame([dice3d(relabel_small_et(Pv[c], t), G[c]) for c in val_cases])
    rows.append({"et_thr": t, **d.mean().round(4).to_dict()})
et = pd.DataFrame(rows); print("\nValidation — relabel small ET:\n", et.to_string(index=False))
best_et = int(et.loc[et["ET"].idxmax(), "et_thr"])
print(f"\nChosen on validation: min_size = {best_ms} voxels, ET threshold = {best_et} voxels")

# ---- 3) apply ONCE to the TEST set ----
P_pp = {c: postprocess(P[c], best_ms, best_et) for c in test_cases}
after_test = mean_dice(test_cases, P_pp)
summary = pd.DataFrame({
    "before mean": before_test.mean(), "after mean": after_test.mean(),
    "before median": before_test.median(), "after median": after_test.median()}).round(4)
print("\nTEST (56 patients) — 3D Dice before vs after post-processing:\n", summary.to_string())

changed = (after_test - before_test).round(4)
changed = changed[(changed.abs() > 0.001).any(axis=1)]
print(f"\nPatients whose score changed: {len(changed)}")
print(pd.concat([before_test.loc[changed.index].round(3).add_suffix(" before"),
                 after_test.loc[changed.index].round(3).add_suffix(" after")], axis=1).to_string())

after_test.to_csv(OUT / "test_results_postprocessed.csv")
pd.Series({"min_size": best_ms, "et_thr": best_et}).to_csv(OUT / "postprocess_params.csv")

# %%
'''Step 1D: Check the ET threshold, then run TTA'''
# ---- (a) quick check: do larger ET thresholds keep "improving"? ----
rows = []
for t in [1500, 2000, 3000, 4000, 6000]:
    d = pd.DataFrame([dice3d(relabel_small_et(Pv[c], t), G[c]) for c in val_cases])
    rows.append({"et_thr": t, "ET mean": round(d["ET"].mean(), 4), "ET median": round(d["ET"].median(), 4),
                 "val patients relabelled": sum(0 < (Pv[c] == 3).sum() < t for c in val_cases)})
print("Validation — larger ET thresholds:\n", pd.DataFrame(rows).to_string(index=False))

# ---- (b) Test-Time Augmentation: average predictions over 4 flips ----
FLIPS = [(), (2,), (3,), (2, 3)]          # none, left-right, front-back, both (on the 160x192 slice)

@torch.no_grad()
def predict_patient_tta(vols):
    img = np.stack([zscore_brain(vols[m]) for m in MODALITIES])
    brain = (img != 0).any(axis=0)
    zs = np.where(brain.any(axis=(0, 1)))[0]; z0, z1 = zs.min(), zs.max() + 1
    x = img[:, X0:X1, Y0:Y1, z0:z1].transpose(0, 3, 1, 2)
    Z = x.shape[1]; probs = []
    for s in range(0, Z, 32):
        idx = [np.clip(np.arange(z - 1, z + 2), 0, Z - 1) for z in range(s, min(Z, s + 32))]
        xb = torch.from_numpy(np.stack([x[:, i].reshape(-1, *x.shape[2:]) for i in idx])).float().to(device)
        acc = 0
        for dims in FLIPS:
            xi = torch.flip(xb, dims) if dims else xb
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                out = model(xi).float().softmax(1)
            acc = acc + (torch.flip(out, dims) if dims else out)
        probs.append((acc / len(FLIPS)).cpu().numpy())
    probs = np.concatenate(probs)
    pred = np.zeros(brain.shape, np.uint8)
    pred[X0:X1, Y0:Y1, z0:z1] = probs.argmax(1).transpose(1, 2, 0)
    pred[~brain] = 0
    return pred

(OUT / "preds_tta").mkdir(exist_ok=True)
P_tta, t0 = {}, time.time()
for i, case in enumerate(val_cases + test_cases, 1):
    vols, _, affine, spacing = load_patient(case)
    P_tta[case] = predict_patient_tta(vols)
    if case in test_cases:
        np.savez_compressed(OUT / "preds_tta" / f"{case}.npz", pred=P_tta[case], gt=G[case],
                            affine=affine, spacing=spacing)
    if i % 10 == 0:
        print(f"{i}/111 done ({time.time()-t0:.0f}s)", flush=True)

tta_val, tta_test = mean_dice(val_cases, P_tta), mean_dice(test_cases, P_tta)
cmp = pd.DataFrame({"val before": before_val.mean(), "val TTA": tta_val.mean(),
                    "test before": before_test.mean(), "test TTA": tta_test.mean()}).round(4)
print("\nMean 3D Dice without vs with TTA:\n", cmp.to_string())
print("\nTTA improves validation mean:", tta_val.mean().mean() > before_val.mean().mean())

# %%
'''
Step 1E: Final configuration (TTA + post-processing, tuned on validation)
Post-processing was tuned on the non-TTA predictions. 
Now we re-tune it on top of TTA, again on validation only, then apply the final pipeline to the test set once.
This cell also saves the final test predictions that Parts 2–5 will use.
'''
# ---- re-tune post-processing on validation, on top of TTA ----
rows = []
for ms in [0, 500, 1000, 2000, 4000]:
    Pm = {c: remove_small_components(P_tta[c], ms) for c in val_cases}
    for t in [0, 300, 500, 1000, 1500, 2000]:
        d = pd.DataFrame([dice3d(relabel_small_et(Pm[c], t), G[c]) for c in val_cases]).mean()
        rows.append({"min_size": ms, "et_thr": t, **d.round(4).to_dict(), "mean": round(d.mean(), 4)})
grid = pd.DataFrame(rows)
best = grid.loc[grid["mean"].idxmax()]
FINAL_MS, FINAL_ET = int(best.min_size), int(best.et_thr)
print("Top 5 settings on validation (TTA):\n", grid.sort_values("mean", ascending=False).head(5).to_string(index=False))
print(f"\nFINAL (chosen on validation): TTA + remove blobs < {FINAL_MS} voxels + relabel ET < {FINAL_ET} voxels")

# ---- apply ONCE to the test set ----
P_final = {c: postprocess(P_tta[c], FINAL_MS, FINAL_ET) for c in test_cases}
final_test = mean_dice(test_cases, P_final)

steps = {"1. Baseline (Phase 1)": before_test, "2. + TTA": tta_test, "3. + TTA + post-processing": final_test}
table = pd.concat({k: pd.concat({"mean": v.mean(), "median": v.median()}, axis=1) for k, v in steps.items()}, axis=1).round(4)
print("\nTEST SET (56 patients) — 3D Dice\n", table.T.to_string())

# ---- save final predictions + per-patient results for Parts 2-5 ----
(OUT / "preds_final").mkdir(exist_ok=True)
for c in test_cases:
    aff, sp = META[c]
    np.savez_compressed(OUT / "preds_final" / f"{c}.npz", pred=P_final[c], gt=G[c], affine=aff, spacing=sp)
final_test.to_csv(OUT / "test_results_final.csv")
pd.Series({"tta_flips": 4, "min_size": FINAL_MS, "et_thr": FINAL_ET}).to_csv(OUT / "final_config.csv")
print("\nSaved:", len(list((OUT / "preds_final").glob("*.npz"))), "final test predictions + test_results_final.csv")

# %%
'''Step 2A: Compute and validate measurements (about 3–5 minutes)'''
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from skimage import measure

def measure_region(mask, affine, spacing):
    """Quantitative descriptors of one binary 3D tumor region."""
    n = int(mask.sum())
    nan = float("nan")
    if n == 0:
        return dict(volume_cm3=0.0, max_diameter_mm=0.0, centroid_x=nan, centroid_y=nan, centroid_z=nan,
                    surface_cm2=0.0, sphericity=nan, elongation=nan)
    vox = np.argwhere(mask)
    pts = vox * spacing                                      # voxel positions in mm
    vol_mm3 = n * float(np.prod(spacing))
    # maximum diameter: largest pairwise distance between convex-hull points
    try:
        hull_pts = pts[ConvexHull(pts).vertices] if n >= 4 else pts
    except Exception:                                        # flat / degenerate regions
        hull_pts = pts[np.random.default_rng(0).choice(n, min(n, 3000), replace=False)]
    dmax = float(pdist(hull_pts).max()) if len(hull_pts) > 1 else 0.0
    # centroid in scanner (world) coordinates via the NIfTI affine
    cx, cy, cz = nib.affines.apply_affine(affine, vox.mean(0))
    # surface area (marching cubes on the cropped, padded mask) and sphericity
    lo, hi = vox.min(0), vox.max(0) + 1
    sub = np.pad(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1).astype(np.uint8)
    verts, faces, _, _ = measure.marching_cubes(sub, 0.5, spacing=tuple(spacing))
    area = measure.mesh_surface_area(verts, faces)
    sph = (np.pi ** (1 / 3)) * (6 * vol_mm3) ** (2 / 3) / area
    # elongation: ratio of the two largest principal axes
    ev = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1] if n > 3 else np.array([1, 1, 1])
    elong = float(np.sqrt(ev[0] / ev[1])) if ev[1] > 0 else nan
    return dict(volume_cm3=vol_mm3 / 1000, max_diameter_mm=dmax, centroid_x=cx, centroid_y=cy, centroid_z=cz,
                surface_cm2=area / 100, sphericity=sph, elongation=elong)

rows, t0 = [], time.time()
for c in test_cases:
    aff, sp = META[c]
    for src, vol in [("pred", P_final[c]), ("gt", G[c])]:
        for r, labs in REGIONS.items():
            rows.append({"case": c, "source": src, "region": r, **measure_region(np.isin(vol, labs), aff, sp)})
M = pd.DataFrame(rows)
M.to_csv(OUT / "measurements_test.csv", index=False)
print(f"Measured {len(test_cases)} patients x 3 regions x (pred, gt) in {time.time()-t0:.0f}s")

# ---- example: one patient ----
ex = M[(M.case == "BraTS20_Training_004")].set_index(["region", "source"]).round(2)
print("\nExample — BraTS20_Training_004:\n", ex[["volume_cm3", "max_diameter_mm", "surface_cm2",
                                                  "sphericity", "elongation"]].to_string())

# ---- agreement: predicted vs ground truth ----
W = M.pivot_table(index=["case", "region"], columns="source",
                  values=["volume_cm3", "max_diameter_mm"]).reset_index()
agree = []
for r in REGIONS:
    s = W[W.region == r]
    for q, unit in [("volume_cm3", "cm3"), ("max_diameter_mm", "mm")]:
        p, g = s[(q, "pred")], s[(q, "gt")]
        agree.append({"region": r, "measure": q, "pearson_r": round(np.corrcoef(p, g)[0, 1], 3),
                      f"mean_abs_error": f"{np.mean(np.abs(p - g)):.2f} {unit}",
                      "median_rel_error_%": round(100 * np.median(np.abs(p - g) / np.maximum(g, 1e-6)), 1),
                      "gt_mean": f"{g.mean():.1f} {unit}"})
agree = pd.DataFrame(agree)
agree.to_csv(OUT / "measurement_agreement.csv", index=False)
print("\nPredicted vs ground truth (56 test patients):\n", agree.to_string(index=False))

# ---- scatter plots: predicted vs true volume ----
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for a, r in zip(ax, REGIONS):
    s = W[W.region == r]; p, g = s[("volume_cm3", "pred")], s[("volume_cm3", "gt")]
    m = max(p.max(), g.max()) * 1.05
    a.scatter(g, p, s=22, alpha=.8); a.plot([0, m], [0, m], "k--", lw=1)
    a.set_title(f"{r}: r = {np.corrcoef(p, g)[0,1]:.3f}"); a.set_xlabel("Ground-truth volume (cm³)")
    a.set_ylabel("Predicted volume (cm³)"); a.set_xlim(0, m); a.set_ylim(0, m); a.grid(alpha=.3)
plt.suptitle("Tumor volume: prediction vs expert annotation (56 test patients)")
plt.tight_layout(); plt.savefig(OUT / "volume_agreement.png", dpi=150); plt.show()

# %%
'''Step 3A: Install the tools and test on one patient

This first step checks that the atlas downloads and that registration works on patient 004. '''
!pip install -q nilearn SimpleITK
import SimpleITK as sitk, tempfile
from nilearn import datasets, image as nimg

# ---------------- standard brain (MNI) + Harvard-Oxford atlas ----------------
mni = datasets.load_mni152_template(resolution=1)            # bundled with nilearn
mni_mask = datasets.load_mni152_brain_mask(resolution=1)
ho_c = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm")
ho_s = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm")
cort = np.asarray(nimg.resample_to_img(ho_c.maps, mni, interpolation="nearest").dataobj).astype(int)
sub  = np.asarray(nimg.resample_to_img(ho_s.maps, mni, interpolation="nearest").dataobj).astype(int)
print("MNI template:", mni.shape, "| cortical labels:", len(ho_c.labels) - 1, "| subcortical labels:", len(ho_s.labels) - 1)

# ---------------- cortical region -> lobe ----------------
def lobe_of(name):
    n = name.lower()
    if "insular" in n: return "Insula"
    if any(k in n for k in ["frontal", "precentral", "paracingulate", "subcallosal", "cingulate gyrus, anterior"]): return "Frontal"
    if any(k in n for k in ["temporal", "planum", "heschl", "parahippocampal"]): return "Temporal"
    if any(k in n for k in ["occipital", "calcarine", "cuneal", "lingual"]): return "Occipital"
    if any(k in n for k in ["parietal", "postcentral", "supramarginal", "angular", "precuneous", "cingulate gyrus, posterior"]): return "Parietal"
    return "Other"
CORT_LOBE = {i: lobe_of(n) for i, n in enumerate(ho_c.labels) if i > 0}
DEEP = {i: n for i, n in enumerate(ho_s.labels) if any(k in n.lower() for k in
        ["thalamus", "caudate", "putamen", "pallidum", "hippocampus", "amygdala", "accumbens", "brain-stem"])}

def to_sitk(arr, ref):
    """numpy (x,y,z) array -> SimpleITK image with the geometry of reference image `ref`."""
    im = sitk.GetImageFromArray(np.ascontiguousarray(arr.transpose(2, 1, 0)))
    im.CopyInformation(ref); return im

def nib_to_sitk(img):
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as f:
        nib.save(img, f.name); return sitk.ReadImage(f.name, sitk.sitkFloat32)

MNI_SITK = nib_to_sitk(nib.Nifti1Image(np.asarray(mni.dataobj, np.float32) * np.asarray(mni_mask.dataobj), mni.affine))

def register_to_mni(case):
    """Affine (12-parameter) registration of the patient's T1 to the MNI brain template."""
    moving = sitk.ReadImage(str(train_dir / case / f"{case}_t1.nii"), sitk.sitkFloat32)
    init = sitk.CenteredTransformInitializer(MNI_SITK, moving, sitk.AffineTransform(3),
                                             sitk.CenteredTransformInitializerFilter.MOMENTS)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(50); R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.1, seed=42)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 200); R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SetInitialTransform(init, inPlace=False)
    tx = R.Execute(MNI_SITK, moving)
    return tx, moving, R.GetMetricValue()

def mask_to_mni(mask, tx, moving):
    out = sitk.Resample(to_sitk(mask.astype(np.uint8), moving), MNI_SITK, tx, sitk.sitkNearestNeighbor, 0)
    return sitk.GetArrayFromImage(out).transpose(2, 1, 0) > 0

# ---------------- test on patient 004 ----------------
case = "BraTS20_Training_004"
t0 = time.time()
tx, moving, metric = register_to_mni(case)
t1_mni = sitk.GetArrayFromImage(sitk.Resample(moving, MNI_SITK, tx, sitk.sitkLinear, 0)).transpose(2, 1, 0)
wt_mni = mask_to_mni(np.isin(P_final[case], REGIONS["WT"]), tx, moving)
print(f"Registration: {time.time()-t0:.1f}s | similarity (lower = better): {metric:.3f} | tumor voxels in MNI: {wt_mni.sum()}")

# visual check: registered patient T1 vs MNI template, with the tumor
mni_arr = np.asarray(mni.dataobj); zc = int(np.argwhere(wt_mni).mean(0)[2])
fig, ax = plt.subplots(1, 3, figsize=(13, 4.5))
ax[0].imshow(mni_arr[:, :, zc].T, cmap="gray", origin="lower"); ax[0].set_title("MNI template")
ax[1].imshow(t1_mni[:, :, zc].T, cmap="gray", origin="lower"); ax[1].set_title("Patient T1 aligned to MNI")
ax[2].imshow(mni_arr[:, :, zc].T, cmap="gray", origin="lower")
ax[2].contour(t1_mni[:, :, zc].T > np.percentile(t1_mni[t1_mni > 0], 20), [0.5], colors="cyan", linewidths=.6)
ax[2].imshow(np.ma.masked_equal(wt_mni[:, :, zc].T.astype(int), 0), cmap="autumn", alpha=.6, origin="lower")
ax[2].set_title("Overlay: patient outline (cyan), tumor (red)")
for a in ax: a.axis("off")
plt.suptitle(f"{case}: alignment check, axial slice {zc}"); plt.tight_layout(); plt.show()

# %%
'''
Step 3B: Hemisphere and lobe for all 56 test patients 

For each patient:

Align T1 to MNI (as in 3A) and carry over both the predicted and the ground-truth tumor.
Hemisphere: in MNI coordinates, x < 0 is the left side of the brain and x > 0 the right. We compute the % of tumor on each side. The result is Left / Right if at least 80% is on one side, otherwise Bilateral (crossing the midline).
Lobe: most gliomas sit in white matter, which the cortical atlas leaves unlabelled. Each tumor voxel is therefore assigned to the nearest cortical region, grouped into a lobe. Voxels inside deep structures (thalamus, basal ganglia, brainstem and so on) are counted as Deep. We report the % of tumor in each lobe and the primary lobe.
Check: do the predicted and ground-truth tumors give the same hemisphere and primary lobe?
'''
from scipy import ndimage

# every brain voxel -> nearest cortical label (fills white matter); computed once
dist, nearest = ndimage.distance_transform_edt(cort == 0, return_indices=True)
cort_filled = cort[tuple(nearest)]
LOBES = ["Frontal", "Temporal", "Parietal", "Occipital", "Insula", "Deep"]

def locate(mask_mni):
    """Hemisphere split and lobe percentages of a tumor mask in MNI space."""
    idx = np.argwhere(mask_mni)
    if len(idx) == 0:
        return dict(hemisphere="none", left_pct=0.0, right_pct=0.0, primary_lobe="none",
                    **{f"{l}_pct": 0.0 for l in LOBES}, mni_x=np.nan, mni_y=np.nan, mni_z=np.nan)
    xyz = nib.affines.apply_affine(mni.affine, idx)
    left, right = 100 * (xyz[:, 0] < 0).mean(), 100 * (xyz[:, 0] > 0).mean()
    hemi = "Left" if left >= 80 else "Right" if right >= 80 else "Bilateral"
    i, j, k = idx.T
    deep = np.isin(sub[i, j, k], list(DEEP))
    lobes = np.where(deep, "Deep", np.vectorize(lambda v: CORT_LOBE.get(v, "Other"))(cort_filled[i, j, k]))
    pct = {l: 100 * (lobes == l).mean() for l in LOBES}
    cx, cy, cz = xyz.mean(0)
    return dict(hemisphere=hemi, left_pct=left, right_pct=right, primary_lobe=max(pct, key=pct.get),
                **{f"{l}_pct": v for l, v in pct.items()}, mni_x=cx, mni_y=cy, mni_z=cz)

rows, t0 = [], time.time()
for n, c in enumerate(test_cases, 1):
    tx, moving, metric = register_to_mni(c)
    for src, vol in [("pred", P_final[c]), ("gt", G[c])]:
        wt = mask_to_mni(np.isin(vol, REGIONS["WT"]), tx, moving)
        rows.append({"case": c, "source": src, "reg_metric": metric, **locate(wt)})
    if n % 10 == 0:
        print(f"{n}/56 done ({time.time()-t0:.0f}s)", flush=True)
L = pd.DataFrame(rows)
L.to_csv(OUT / "location_test.csv", index=False)

# ---- agreement between predicted and ground-truth location ----
lp, lg = L[L.source == "pred"].set_index("case"), L[L.source == "gt"].set_index("case")
print(f"\nSame hemisphere (pred vs GT):   {100*(lp.hemisphere == lg.hemisphere).mean():.1f}% of 56 patients")
print(f"Same primary lobe (pred vs GT): {100*(lp.primary_lobe == lg.primary_lobe).mean():.1f}% of 56 patients")
print("\nPrimary lobe distribution (GT):", lg.primary_lobe.value_counts().to_dict())
print("Hemisphere distribution (GT):  ", lg.hemisphere.value_counts().to_dict())

show = lp[["hemisphere", "left_pct", "right_pct", "primary_lobe"] + [f"{l}_pct" for l in LOBES]].round(0)
print("\nPredicted location, first 10 test patients:\n", show.head(10).to_string())

# %%
'''
Part 4: Explainability (Grad-CAM)

Idea: Grad-CAM shows which parts of the image drove the model’s decision. For a chosen layer, we take the feature maps and the gradient of the model’s tumor score with respect to them. We weight each feature map by its average gradient and sum them, giving a heatmap. Red means “this area pushed the model towards predicting tumor”.

For segmentation (the Seg-Grad-CAM variant), the score is the model’s output for a tumor class, summed over the pixels it predicted as that class. We compute this separately for WT, TC and ET.

Which layer? Deeper layers (bottleneck) give coarse but “semantic” maps. Later decoder layers give sharper maps. We compare 4 layers and choose using numbers, not just looks:

Energy inside the tumor: what % of the heatmap falls inside the true tumor.
Pointing game: whether the heatmap’s hottest pixel lies inside the true tumor.
Step 4A: Grad-CAM for one patient, comparing 4 layers
'''
LAYERS = {"bottleneck (10x12)": model.bottleneck, "dec4 (20x24)": model.dec4,
          "dec3 (40x48)": model.dec3, "dec2 (80x96)": model.dec2}

def prep(vols):
    """Normalised, cropped volume (4, Z, 160, 192) and the first brain slice index z0 — as in prediction."""
    img = np.stack([zscore_brain(vols[m]) for m in MODALITIES])
    brain = (img != 0).any(axis=0)
    zs = np.where(brain.any(axis=(0, 1)))[0]
    return img[:, X0:X1, Y0:Y1, zs.min():zs.max() + 1].transpose(0, 3, 1, 2), zs.min()

def slice_input(x, z):
    i = np.clip(np.arange(z - 1, z + 2), 0, x.shape[1] - 1)
    return torch.from_numpy(x[:, i].reshape(-1, *x.shape[2:])).float()[None].to(device)

def grad_cam(xin, layer, classes):
    """Seg-Grad-CAM: explain the model's score for `classes`, summed over the pixels it predicted as them."""
    store = {}
    def fwd_hook(m, i, o):
        store["A"] = o
        o.register_hook(lambda g: store.__setitem__("G", g))
    h = layer.register_forward_hook(fwd_hook)
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        logits = model(xin)                                           # (1, 4, 160, 192), full precision
        pred = logits.argmax(1)[0]
        region = torch.isin(pred, torch.tensor(classes, device=device))
        if region.sum() == 0:
            h.remove(); return np.zeros(pred.shape, np.float32), pred.cpu().numpy()
        score = (logits[0, classes].sum(0) * region).sum()
        score.backward()
    h.remove()
    A, Gr = store["A"][0], store["G"][0]                              # (C, h, w)
    cam = F.relu((Gr.mean(dim=(1, 2))[:, None, None] * A).sum(0))
    cam = F.interpolate(cam[None, None], size=pred.shape, mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), pred.cpu().numpy()

def heat(ax, base, cam, title):
    ax.imshow(base.T, cmap="gray", origin="lower")
    ax.imshow(np.ma.masked_less(cam.T, 0.05), cmap="jet", alpha=0.5, origin="lower", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9); ax.axis("off")

# ---- patient 004, slice with the largest tumor ----
case = "BraTS20_Training_004"
vols, gt, _, _ = load_patient(case)
x, z0 = prep(vols)
zf = int(np.argmax(np.isin(gt, REGIONS["WT"]).sum(axis=(0, 1))))          # slice in the full volume
z = zf - z0                                                               # same slice in the cropped volume
xin = slice_input(x, z)
gt_s = gt[X0:X1, Y0:Y1, zf]
cmap = plt.matplotlib.colors.ListedColormap(["none", "red", "yellow", "lime"])

fig, ax = plt.subplots(3, 6, figsize=(20, 10))
for r_i, (r, labs) in enumerate(REGIONS.items()):
    flair = x[3, z]
    ax[r_i, 0].imshow(flair.T, cmap="gray", origin="lower"); ax[r_i, 0].set_ylabel(r)
    ax[r_i, 0].set_title(f"{r}: FLAIR slice {zf}", fontsize=9); ax[r_i, 0].set_xticks([]); ax[r_i, 0].set_yticks([])
    for j, (lname, layer) in enumerate(LAYERS.items()):
        cam, pred_s = grad_cam(xin, layer, labs)
        heat(ax[r_i, j + 1], flair, cam, f"Grad-CAM {lname}")
    ax[r_i, 5].imshow(flair.T, cmap="gray", origin="lower")
    ax[r_i, 5].imshow(np.isin(pred_s, labs).T * np.where(np.isin(pred_s, labs), pred_s, 0).T, cmap=cmap,
                      vmin=0, vmax=3, alpha=.6, origin="lower")
    ax[r_i, 5].set_title(f"Prediction ({r})", fontsize=9); ax[r_i, 5].axis("off")
plt.suptitle(f"{case}: Grad-CAM for WT / TC / ET at four network layers", fontsize=13)
plt.tight_layout(); plt.savefig(OUT / "gradcam_layers_004.png", dpi=120); plt.show()

# %%
'''
Step 4B: Grad-CAM quality on all 56 test patients (about 3–4 minutes)

For each patient, at the slice with the largest tumor, for each layer and region:

Energy in tumor: the % of the heatmap that falls inside the true tumor (WT), and inside the specific region (TC or ET).
Pointing game: whether the hottest pixel lies inside the true tumor.
Baseline for comparison: the % of the brain slice that is tumor. A random heatmap would score about that much, so a useful layer must score well above it.

Then it picks the best layer and draws the heatmaps for good cases and failure cases (141, 275, 177) for the discussion.
'''
rows, t0 = [], time.time()
for c in test_cases:
    vols, gt, _, _ = load_patient(c)
    x, z0 = prep(vols)
    zf = int(np.argmax(np.isin(gt, REGIONS["WT"]).sum(axis=(0, 1)))); z = zf - z0
    xin = slice_input(x, z)
    gts = gt[X0:X1, Y0:Y1, zf]
    wt = np.isin(gts, REGIONS["WT"]); brain = (x[:, z] != 0).any(0)
    for r, labs in REGIONS.items():
        reg = np.isin(gts, labs)
        for lname, layer in LAYERS.items():
            cam, _ = grad_cam(xin, layer, labs)
            tot = cam.sum()
            rows.append({"case": c, "region": r, "layer": lname, "empty": tot == 0,
                         "energy_in_tumor": cam[wt].sum() / tot if tot > 0 else np.nan,
                         "energy_in_region": cam[reg].sum() / tot if tot > 0 and reg.any() else np.nan,
                         "pointing_hit": bool(wt.flat[cam.argmax()]) if tot > 0 else False,
                         "tumor_area_frac": wt.sum() / max(brain.sum(), 1)})
C = pd.DataFrame(rows); C.to_csv(OUT / "gradcam_metrics_test.csv", index=False)
print(f"Grad-CAM computed for {len(test_cases)} patients in {time.time()-t0:.0f}s")

summ = C.groupby(["layer", "region"]).agg(
    energy_in_tumor=("energy_in_tumor", "mean"), energy_in_region=("energy_in_region", "mean"),
    pointing_game=("pointing_hit", "mean"), empty_maps=("empty", "sum")).round(3)
summ[["energy_in_tumor", "energy_in_region", "pointing_game"]] *= 100
print("\nGrad-CAM localisation (%), 56 test patients:\n", summ.round(1).to_string())
print(f"\nBaseline (random heatmap): tumor covers on average {100*C.tumor_area_frac.mean():.1f}% of the brain slice")

layer_score = C.groupby("layer").energy_in_tumor.mean()
BEST_LAYER = layer_score.idxmax()
print("\nMean energy inside tumor per layer:", (100 * layer_score).round(1).to_dict())
print("Chosen layer:", BEST_LAYER)

# ---- figure: good cases and failure cases with the chosen layer ----
show_cases = ["BraTS20_Training_004", "BraTS20_Training_014", "BraTS20_Training_016",
              "BraTS20_Training_141", "BraTS20_Training_275", "BraTS20_Training_177"]
cmap = plt.matplotlib.colors.ListedColormap(["none", "red", "yellow", "lime"])
fig, ax = plt.subplots(len(show_cases), 6, figsize=(19, 3.3 * len(show_cases)))
for i, c in enumerate(show_cases):
    vols, gt, _, _ = load_patient(c)
    x, z0 = prep(vols)
    zf = int(np.argmax(np.isin(gt, REGIONS["WT"]).sum(axis=(0, 1)))); z = zf - z0
    xin = slice_input(x, z); flair = x[3, z]
    d = dice3d(P_final[c], G[c])
    ax[i, 0].imshow(flair.T, cmap="gray", origin="lower")
    ax[i, 0].set_title(f"{c[-3:]} · WT {d['WT']:.2f} TC {d['TC']:.2f} ET {d['ET']:.2f}", fontsize=9)
    ax[i, 1].imshow(flair.T, cmap="gray", origin="lower")
    ax[i, 1].imshow(gt[X0:X1, Y0:Y1, zf].T, cmap=cmap, vmin=0, vmax=3, alpha=.6, origin="lower"); ax[i, 1].set_title("Ground truth", fontsize=9)
    ax[i, 2].imshow(flair.T, cmap="gray", origin="lower")
    ax[i, 2].imshow(P_final[c][X0:X1, Y0:Y1, zf].T, cmap=cmap, vmin=0, vmax=3, alpha=.6, origin="lower"); ax[i, 2].set_title("Prediction", fontsize=9)
    for j, (r, labs) in enumerate(REGIONS.items()):
        cam, _ = grad_cam(xin, LAYERS[BEST_LAYER], labs)
        heat(ax[i, 3 + j], flair, cam, f"Grad-CAM {r}")
    for a in ax[i]: a.axis("off")
plt.suptitle(f"Grad-CAM ({BEST_LAYER}) — good cases (top 3) and failure cases (bottom 3)", fontsize=13)
plt.tight_layout(); plt.savefig(OUT / "gradcam_cases.png", dpi=110); plt.show()

# %%
'''Step 5A: Generate reports for all 56 test patients'''
import json

def cam_reliability(case, pred_full):
    """% of the dec3 Grad-CAM (WT) inside the predicted tumor, at the slice with the largest predicted tumor."""
    vols, _, _, _ = load_patient(case)
    x, z0 = prep(vols)
    zf = int(np.argmax(np.isin(pred_full, REGIONS["WT"]).sum(axis=(0, 1)))); z = zf - z0
    cam, _ = grad_cam(slice_input(x, z), LAYERS[BEST_LAYER], REGIONS["WT"])
    brain = (x[:, z] != 0).any(0); cam = cam * brain                      # ignore padding artefacts outside the brain
    tum = np.isin(pred_full[X0:X1, Y0:Y1, zf], REGIONS["WT"])
    return float(100 * cam[tum].sum() / cam.sum()) if cam.sum() > 0 else 0.0, zf

def build_report(case):
    m = M[(M.case == case) & (M.source == "pred")].set_index("region")
    loc = L[(L.case == case) & (L.source == "pred")].iloc[0]
    wt, tc, et = (m.loc[r, "volume_cm3"] for r in ["WT", "TC", "ET"])
    rel, zf = cam_reliability(case, P_final[case])
    lobes = {l: round(float(loc[f"{l}_pct"]), 1) for l in LOBES if loc[f"{l}_pct"] >= 5}
    return {
        "patient": case,
        "tumor_detected": bool(wt >= 0.1),
        "volumes_cm3": {"whole_tumor": round(wt, 2), "tumor_core": round(tc, 2), "enhancing_tumor": round(et, 2),
                        "necrotic_core": round(max(tc - et, 0), 2), "edema": round(max(wt - tc, 0), 2)},
        "max_diameter_mm": {r: round(float(m.loc[r, "max_diameter_mm"]), 1) for r in REGIONS},
        "centroid_mm": [round(float(m.loc["WT", k]), 1) for k in ["centroid_x", "centroid_y", "centroid_z"]],
        "shape_whole_tumor": {"surface_cm2": round(float(m.loc["WT", "surface_cm2"]), 1),
                              "sphericity": round(float(m.loc["WT", "sphericity"]), 2),
                              "elongation": round(float(m.loc["WT", "elongation"]), 2)},
        "location": {"hemisphere": loc.hemisphere, "left_pct": round(float(loc.left_pct), 1),
                     "right_pct": round(float(loc.right_pct), 1), "primary_lobe": loc.primary_lobe,
                     "lobe_involvement_pct": lobes},
        "explainability": {"method": f"Grad-CAM ({BEST_LAYER})", "slice": zf,
                           "attention_inside_tumor_pct": round(rel, 1),
                           "assessment": "consistent" if rel >= 40 else "check manually"},
        "model": {"name": "2.5D Multi-Slice U-Net", "tta": "4 flips",
                  "postprocessing": f"blobs < {FINAL_MS} voxels removed, ET < {FINAL_ET} voxels relabelled"},
    }

def report_text(r):
    if not r["tumor_detected"]:
        return f"{r['patient']}: no tumor detected."
    v, loc, sh, ex = r["volumes_cm3"], r["location"], r["shape_whole_tumor"], r["explainability"]
    hemi = {"Left": "left hemisphere", "Right": "right hemisphere",
            "Bilateral": "both hemispheres (crossing the midline)"}[loc["hemisphere"]]
    others = [f"{k.lower()} ({p:.0f}%)" for k, p in loc["lobe_involvement_pct"].items() if k != loc["primary_lobe"]]
    lobe_txt = f"predominantly the {loc['primary_lobe'].lower()} lobe" if loc["primary_lobe"] != "Deep" \
               else "predominantly deep structures"
    shape = "irregular" if sh["sphericity"] < 0.6 else "moderately regular" if sh["sphericity"] < 0.8 else "compact, near-spherical"
    et_frac = 100 * v["enhancing_tumor"] / v["whole_tumor"]
    return (
        f"A tumor is detected in the {hemi}, involving {lobe_txt}"
        + (f", with extension into the {', '.join(others)}" if others else "") + ". "
        f"The whole tumor measures {v['whole_tumor']:.1f} cm³ with a maximum diameter of "
        f"{r['max_diameter_mm']['WT']:.0f} mm. It consists of an enhancing component of {v['enhancing_tumor']:.1f} cm³ "
        f"({et_frac:.0f}% of the tumor), a necrotic/non-enhancing core of {v['necrotic_core']:.1f} cm³ and "
        f"peritumoral edema of {v['edema']:.1f} cm³. The tumor shape is {shape} (sphericity {sh['sphericity']:.2f}). "
        f"Model attention (Grad-CAM): {ex['attention_inside_tumor_pct']:.0f}% inside the predicted tumor — "
        f"{'the prediction is based on the tumor region' if ex['assessment'] == 'consistent' else 'low attention on the tumor; review this result manually'}. "
        "This is an automated research-prototype analysis and must be confirmed by a radiologist."
    )

(OUT / "reports").mkdir(exist_ok=True)
REPORTS = {}
for c in test_cases:
    r = build_report(c); r["summary"] = report_text(r); REPORTS[c] = r
    json.dump(r, open(OUT / "reports" / f"{c}.json", "w"), indent=2)

for c in ["BraTS20_Training_004", "BraTS20_Training_275"]:
    print("=" * 100, f"\n{c}\n", REPORTS[c]["summary"], "\n")
print(json.dumps(REPORTS["BraTS20_Training_004"], indent=2))

rel = pd.Series({c: r["explainability"]["attention_inside_tumor_pct"] for c, r in REPORTS.items()})
flag = rel < 40
d_final = final_test.loc[rel.index]
print(f"\nReliability flag ('check manually'): {flag.sum()} of 56 patients")
print("Mean Dice of flagged vs not flagged:\n",
      pd.DataFrame({"flagged": d_final[flag].mean(), "not flagged": d_final[~flag].mean()}).round(3).to_string())

# %%
'''Step 5B: Fix the summaries and regenerate (a few seconds)'''
def report_text(r):
    if not r["tumor_detected"]:
        return f"{r['patient']}: no tumor detected."
    v, loc, sh, ex = r["volumes_cm3"], r["location"], r["shape_whole_tumor"], r["explainability"]
    hemi = {"Left": "left hemisphere", "Right": "right hemisphere",
            "Bilateral": "both hemispheres (crossing the midline)"}[loc["hemisphere"]]
    name = lambda k: "deep structures" if k == "Deep" else ("the insula" if k == "Insula" else f"{k.lower()} lobe")
    others = sorted([(p, k) for k, p in loc["lobe_involvement_pct"].items() if k != loc["primary_lobe"]], reverse=True)
    parts = [f"{name(k).replace(' lobe', '')} ({p:.0f}%)" if k not in ("Deep", "Insula") else f"{name(k)} ({p:.0f}%)"
             for p, k in others]
    ext = ""
    if parts:
        joined = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        lobes_word = " lobes" if sum(k not in ("Deep", "Insula") for _, k in others) > 1 else (
                     " lobe" if any(k not in ("Deep", "Insula") for _, k in others) else "")
        ext = f", with extension into the {joined}{lobes_word if not parts[-1].startswith(('deep', 'the insula')) else ''}"
    prim = "deep brain structures" if loc["primary_lobe"] == "Deep" else name(loc["primary_lobe"])
    shape = ("irregular" if sh["sphericity"] < 0.6 else "moderately regular" if sh["sphericity"] < 0.8
             else "compact and near-spherical")
    et_txt = (f"an enhancing component of {v['enhancing_tumor']:.1f} cm³ "
              f"({100 * v['enhancing_tumor'] / v['whole_tumor']:.0f}% of the tumor)"
              if v["enhancing_tumor"] >= 0.1 else "no enhancing component")
    c = r["centroid_mni_mm"]
    return (f"A tumor is detected in the {hemi}, located predominantly in the {prim}{ext}. "
            f"The tumor centre lies at MNI coordinates ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f}) mm. "
            f"The whole tumor measures {v['whole_tumor']:.1f} cm³ with a maximum diameter of "
            f"{r['max_diameter_mm']['WT']:.0f} mm. It consists of {et_txt}, a necrotic/non-enhancing core of "
            f"{v['necrotic_core']:.1f} cm³ and peritumoral edema of {v['edema']:.1f} cm³. "
            f"The tumor shape is {shape} (sphericity {sh['sphericity']:.2f}). "
            f"Model attention (Grad-CAM): {ex['attention_inside_tumor_pct']:.0f}% inside the predicted tumor — "
            + ("the prediction is based on the tumor region. " if ex["assessment"] == "consistent"
               else "low attention on the tumor; this result should be reviewed manually. ")
            + "This is an automated research-prototype analysis and must be confirmed by a radiologist.")

for c, r in REPORTS.items():
    loc = L[(L.case == c) & (L.source == "pred")].iloc[0]
    r.pop("centroid_mm", None)
    r["centroid_mni_mm"] = [round(float(loc.mni_x), 1), round(float(loc.mni_y), 1), round(float(loc.mni_z), 1)]
    r["summary"] = report_text(r)
    json.dump(r, open(OUT / "reports" / f"{c}.json", "w"), indent=2)

for c in ["BraTS20_Training_004", "BraTS20_Training_275", "BraTS20_Training_014"]:
    print(f"{c}\n{REPORTS[c]['summary']}\n")

# bundle all Phase 2 results for download
files = ["test_results_final.csv", "final_config.csv", "measurements_test.csv", "measurement_agreement.csv",
         "location_test.csv", "gradcam_metrics_test.csv", "volume_agreement.png", "gradcam_cases.png",
         "gradcam_layers_004.png"]
import zipfile
with zipfile.ZipFile(OUT / "phase2_results.zip", "w") as z:
    for f in files: z.write(OUT / f, f)
    for f in (OUT / "reports").glob("*.json"): z.write(f, f"reports/{f.name}")
print("phase2_results.zip ready:", round((OUT / "phase2_results.zip").stat().st_size / 1e6, 2), "MB")

# %%
'''Step 5C: Final text generator'''
def region_name(k):
    return {"Deep": "deep structures", "Insula": "the insula"}.get(k, f"the {k.lower()} lobe")

def join_and(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

def report_text(r):
    if not r["tumor_detected"]:
        return f"{r['patient']}: no tumor detected."
    v, loc, sh, ex, c = (r["volumes_cm3"], r["location"], r["shape_whole_tumor"],
                         r["explainability"], r["centroid_mni_mm"])
    hemi = {"Left": "left hemisphere", "Right": "right hemisphere",
            "Bilateral": "both hemispheres, crossing the midline"}[loc["hemisphere"]]
    others = sorted([(p, k) for k, p in loc["lobe_involvement_pct"].items() if k != loc["primary_lobe"]], reverse=True)
    ext = (", extending into " + join_and([f"{region_name(k)} ({p:.0f}%)" for p, k in others])) if others else ""
    shape = ("irregular" if sh["sphericity"] < 0.6 else "moderately regular" if sh["sphericity"] < 0.8
             else "compact and near-spherical")
    if v["enhancing_tumor"] >= 0.1:
        comp = (f"It consists of an enhancing component of {v['enhancing_tumor']:.1f} cm³ "
                f"({100 * v['enhancing_tumor'] / v['whole_tumor']:.0f}% of the tumor), a necrotic/non-enhancing "
                f"core of {v['necrotic_core']:.1f} cm³ and peritumoral edema of {v['edema']:.1f} cm³.")
    else:
        comp = (f"No enhancing component is detected; the necrotic/non-enhancing core measures "
                f"{v['necrotic_core']:.1f} cm³ and the peritumoral edema {v['edema']:.1f} cm³.")
    return (f"A tumor is detected in the {hemi}, located predominantly in {region_name(loc['primary_lobe'])}{ext}. "
            f"The tumor centre lies at MNI coordinates ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f}) mm. "
            f"The whole tumor measures {v['whole_tumor']:.1f} cm³ with a maximum diameter of "
            f"{r['max_diameter_mm']['WT']:.0f} mm. {comp} "
            f"The tumor shape is {shape} (sphericity {sh['sphericity']:.2f}). "
            f"Model attention (Grad-CAM): {ex['attention_inside_tumor_pct']:.0f}% inside the predicted tumor, "
            + ("indicating that the prediction is based on the tumor region. " if ex["assessment"] == "consistent"
               else "which is low; this result should be reviewed manually. ")
            + "This is an automated research-prototype analysis and must be confirmed by a radiologist.")

for c, r in REPORTS.items():
    r["summary"] = report_text(r)
    json.dump(r, open(OUT / "reports" / f"{c}.json", "w"), indent=2)
for c in ["BraTS20_Training_275", "BraTS20_Training_014"]:
    print(f"{c}\n{REPORTS[c]['summary']}\n")

import zipfile
files = ["test_results_final.csv", "final_config.csv", "measurements_test.csv", "measurement_agreement.csv",
         "location_test.csv", "gradcam_metrics_test.csv", "volume_agreement.png", "gradcam_cases.png",
         "gradcam_layers_004.png"]
with zipfile.ZipFile(OUT / "phase2_results.zip", "w") as z:
    for f in files: z.write(OUT / f, f)
    for f in (OUT / "reports").glob("*.json"): z.write(f, f"reports/{f.name}")
print("phase2_results.zip ready:", round((OUT / "phase2_results.zip").stat().st_size / 1e6, 2), "MB")
