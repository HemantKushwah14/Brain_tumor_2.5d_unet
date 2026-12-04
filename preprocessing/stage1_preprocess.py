# %% [markdown]
# # Stage 1: preprocessing (BraTS 2020)
# Reads the BraTS NIfTI files and writes for each patient:
# - `vols/<case>_img.npy`: (4, Z, 160, 192) float16, T1/T1ce/T2/FLAIR, z-scored
# - `vols/<case>_seg.npy`: (Z, 160, 192) uint8, labels 0-3 (4 -> 3)
# - `meta.json`, `splits.json`, `slice_index.csv`

# %%
!pip install -q nibabel

# %%
import os, glob, json, random
import numpy as np
import nibabel as nib
from multiprocessing import Pool

# Config
INPUT_ROOT = "/kaggle/input"
OUT_DIR    = "/kaggle/working/prep"
MODALITIES = ["t1", "t1ce", "t2", "flair"]   # channel order used everywhere in the project
# In-plane crop of the 240x240 BraTS grid (brain sits well inside this box)
X0, X1 = 40, 200      # 160 px  (left-right)
Y0, Y1 = 24, 216      # 192 px  (anterior-posterior)
SEED = 42
SPLIT = (0.70, 0.15, 0.15)
N_WORKERS = 4
os.makedirs(f"{OUT_DIR}/vols", exist_ok=True)

# Locate the training case folders wherever the dataset is mounted
case_dirs = sorted(d for d in glob.glob(f"{INPUT_ROOT}/**/BraTS20_Training_*", recursive=True)
                   if os.path.isdir(d))
print("Cases found:", len(case_dirs))
assert len(case_dirs) > 0, "Dataset not found - did you attach the BraTS2020 dataset via 'Add Input'?"
print(case_dirs[0])

# %%
def find_file(case_dir, case, mod):
    """Return the NIfTI path for a modality. Handles .nii / .nii.gz and the
    mis-named segmentation file in case 355 (W39_1998.09.19_Segm.nii)."""
    for ext in (".nii", ".nii.gz"):
        p = os.path.join(case_dir, f"{case}_{mod}{ext}")
        if os.path.exists(p):
            return p
    if mod == "seg":
        cands = [f for f in glob.glob(os.path.join(case_dir, "*.nii*")) if "seg" in os.path.basename(f).lower()]
        if cands:
            return cands[0]
    return None


def zscore_brain(vol):
    """Z-score using brain (non-zero) voxels only; background stays 0."""
    mask = vol > 0
    out = np.zeros_like(vol, dtype=np.float32)
    if mask.sum() > 0:
        v = vol[mask]
        out[mask] = (v - v.mean()) / (v.std() + 1e-8)
    return np.clip(out, -5, 5)


def process_case(case_dir):
    case = os.path.basename(case_dir)
    try:
        paths = {m: find_file(case_dir, case, m) for m in MODALITIES + ["seg"]}
        if any(p is None for p in paths.values()):
            return case, None, f"missing files: {[m for m, p in paths.items() if p is None]}"

        ref = nib.load(paths["flair"])
        affine, spacing = ref.affine, ref.header.get_zooms()[:3]

        imgs = [np.asarray(nib.load(paths[m]).dataobj, dtype=np.float32) for m in MODALITIES]  # each (240,240,155)
        seg  = np.asarray(nib.load(paths["seg"]).dataobj).astype(np.uint8)
        seg[seg == 4] = 3                                   # BraTS label 4 -> 3 (no label 3 in BraTS)

        # Keep only axial slices that contain brain (saves ~10-15% space)
        brain = np.any(np.stack(imgs) > 0, axis=0)          # (240,240,155)
        zs = np.where(brain.any(axis=(0, 1)))[0]
        Z0, Z1 = int(zs.min()), int(zs.max()) + 1

        tumor_lost = int((seg > 0).sum() - (seg[X0:X1, Y0:Y1] > 0).sum())   # sanity: tumor outside crop box

        img = np.stack([zscore_brain(v) for v in imgs])     # (4,240,240,155)
        img = img[:, X0:X1, Y0:Y1, Z0:Z1]                   # (4,160,192,Z)
        seg = seg[X0:X1, Y0:Y1, Z0:Z1]                      # (160,192,Z)

        # Move z to the front: slices are indexed as [.., z, H, W]
        img = np.ascontiguousarray(img.transpose(0, 3, 1, 2)).astype(np.float16)   # (4,Z,160,192)
        seg = np.ascontiguousarray(seg.transpose(2, 0, 1))                         # (Z,160,192)

        np.save(f"{OUT_DIR}/vols/{case}_img.npy", img)
        np.save(f"{OUT_DIR}/vols/{case}_seg.npy", seg)

        meta = dict(case=case, z0=Z0, z1=Z1, x0=X0, x1=X1, y0=Y0, y1=Y1,
                    orig_shape=list(ref.shape[:3]), spacing=[float(s) for s in spacing],
                    affine=np.asarray(affine).tolist(),
                    tumor_voxels=int((seg > 0).sum()), tumor_lost_by_crop=tumor_lost)
        has_tumor = (seg > 0).any(axis=(1, 2)).astype(int).tolist()
        return case, (meta, has_tumor), "ok"
    except Exception as e:
        return case, None, f"error: {e}"

# %%
# Quick test on one case before running everything
c, res, msg = process_case(case_dirs[0])
print(c, msg)
img = np.load(f"{OUT_DIR}/vols/{c}_img.npy"); seg = np.load(f"{OUT_DIR}/vols/{c}_seg.npy")
print("img", img.shape, img.dtype, " seg", seg.shape, np.unique(seg))

# %%
# Run all cases in parallel (~10-20 min on Kaggle)
with Pool(N_WORKERS) as pool:
    results = pool.map(process_case, case_dirs, chunksize=4)

meta, rows, failed = {}, [], []
for case, res, msg in results:
    if res is None:
        failed.append((case, msg)); continue
    m, has_tumor = res
    meta[case] = m
    rows += [(case, z, t) for z, t in enumerate(has_tumor)]
print(f"OK: {len(meta)}   failed: {len(failed)}")
for f in failed: print("  ", f)
lost = {c: m["tumor_lost_by_crop"] for c, m in meta.items() if m["tumor_lost_by_crop"] > 0}
print("Cases with tumor voxels cut off by the crop:", len(lost), lost)   # expect 0 or a handful of tiny values

# %%
# Patient-level split (no patient appears in two splits)
cases = sorted(meta.keys())
random.Random(SEED).shuffle(cases)
n_tr = int(SPLIT[0] * len(cases)); n_va = int(SPLIT[1] * len(cases))
splits = {"train": sorted(cases[:n_tr]),
          "val":   sorted(cases[n_tr:n_tr + n_va]),
          "test":  sorted(cases[n_tr + n_va:])}
print({k: len(v) for k, v in splits.items()})

with open(f"{OUT_DIR}/meta.json", "w") as f:   json.dump(meta, f)
with open(f"{OUT_DIR}/splits.json", "w") as f: json.dump(splits, f, indent=1)
with open(f"{OUT_DIR}/slice_index.csv", "w") as f:
    f.write("case,z,has_tumor\n")
    f.writelines(f"{c},{z},{t}\n" for c, z, t in rows)

n_t = sum(r[2] for r in rows)
print(f"Total slices: {len(rows)}  with tumor: {n_t} ({100*n_t/len(rows):.1f}%)")

# %%
# Sanity-check visual: the 2.5D input for one tumor slice (3 neighbouring slices x FLAIR) + mask
import matplotlib.pyplot as plt
case = splits["train"][0]
img = np.load(f"{OUT_DIR}/vols/{case}_img.npy", mmap_mode="r")
seg = np.load(f"{OUT_DIR}/vols/{case}_seg.npy", mmap_mode="r")
z = int(np.argmax((seg > 0).sum(axis=(1, 2))))          # slice with largest tumor area
fig, ax = plt.subplots(1, 4, figsize=(14, 4))
for i, dz in enumerate([-1, 0, 1]):
    ax[i].imshow(img[3, z + dz], cmap="gray"); ax[i].set_title(f"FLAIR z{dz:+d}"); ax[i].axis("off")
ax[3].imshow(img[3, z], cmap="gray"); ax[3].imshow(np.ma.masked_equal(seg[z], 0), cmap="jet", alpha=0.5, vmin=0, vmax=3)
ax[3].set_title("Mask (1 NCR, 2 ED, 3 ET)"); ax[3].axis("off")
plt.suptitle(f"{case}  slice {z}"); plt.tight_layout(); plt.show()

!du -sh {OUT_DIR}
