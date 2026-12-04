# %% [markdown]
# # Stage 2: train the 2.5D U-Net
# Input per slice z: slices z-1, z, z+1 of all 4 sequences (12 channels).
# Output: best_model.pth, history.csv, curves.png, test_results.csv, test_examples.png

# %%
import os, glob, json, random, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# Config
N_SLICES   = 3        # 3 = proposed 2.5D model (12 channels).  1 = 2D baseline (4 channels) - for later
EPOCHS     = 25
BATCH      = 16
LR         = 1e-3
BASE_CH    = 32       # U-Net width
EMPTY_FRAC = 0.3      # per epoch, add (EMPTY_FRAC x #tumor slices) random no-tumor slices
VAL_CASES  = 20       # val patients used for the per-epoch 3D Dice (all are used for the final test)
SEED       = 42
OUT        = "/kaggle/working"
K = N_SLICES // 2
IN_CH = 4 * N_SLICES
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

PREP = os.path.dirname(glob.glob("/kaggle/input/**/splits.json", recursive=True)[0])
print("Preprocessed data:", PREP)
splits = json.load(open(f"{PREP}/splits.json"))
index  = pd.read_csv(f"{PREP}/slice_index.csv")
print({k: len(v) for k, v in splits.items()}, "| total slices:", len(index))

# %%
# Data
_cache = {}
def load_case(case):
    """Memory-mapped volumes: img (4,Z,H,W) float16, seg (Z,H,W) uint8."""
    if case not in _cache:
        _cache[case] = (np.load(f"{PREP}/vols/{case}_img.npy", mmap_mode="r"),
                        np.load(f"{PREP}/vols/{case}_seg.npy", mmap_mode="r"))
    return _cache[case]

def make_input(img, z, k=K):
    """2.5D input for slice z: slices z-k..z+k of every modality -> (4*(2k+1), H, W).
    At the top/bottom of the volume the edge slice is repeated."""
    Z = img.shape[1]
    idx = np.clip(np.arange(z - k, z + k + 1), 0, Z - 1)
    x = img[:, idx]                                   # (4, N, H, W)
    return np.asarray(x, dtype=np.float32).reshape(-1, *x.shape[2:])


class SliceDS(Dataset):
    def __init__(self, rows, augment=False):
        self.rows, self.augment = rows, augment
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        case, z = self.rows[i]
        img, seg = load_case(case)
        x = make_input(img, z)
        y = np.asarray(seg[z], dtype=np.int64)
        if self.augment:
            if random.random() < 0.5: x, y = x[:, ::-1], y[::-1]          # flip left-right
            if random.random() < 0.5: x, y = x[:, :, ::-1], y[:, ::-1]    # flip anterior-posterior
            if random.random() < 0.5:                                      # intensity scale/shift
                x = x * random.uniform(0.9, 1.1) + random.uniform(-0.1, 0.1)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


train_idx = index[index.case.isin(splits["train"])]
tumor_rows = list(train_idx[train_idx.has_tumor == 1][["case", "z"]].itertuples(index=False, name=None))
empty_rows = list(train_idx[train_idx.has_tumor == 0][["case", "z"]].itertuples(index=False, name=None))
print(f"Train slices: {len(tumor_rows)} with tumor, {len(empty_rows)} without")

def train_loader():
    """Resampled every epoch: all tumor slices + a random subset of empty slices."""
    rows = tumor_rows + random.sample(empty_rows, min(len(empty_rows), int(EMPTY_FRAC * len(tumor_rows))))
    return DataLoader(SliceDS(rows, augment=True), batch_size=BATCH, shuffle=True,
                      num_workers=4, pin_memory=True, drop_last=True, persistent_workers=False)

# quick check
x, y = SliceDS(tumor_rows[:1])[0]
print("input", tuple(x.shape), " target", tuple(y.shape), " labels", y.unique().tolist())

# %%
# Model: 2D U-Net
class DoubleConv(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class UNet(nn.Module):
    """2D U-Net with named layers (same names as app.py and the Stage 3 notebook)."""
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

model = UNet(IN_CH, 4, BASE_CH).to(dev)
print(f"Params: {sum(p.numel() for p in model.parameters())/1e6:.2f} M   in_channels={IN_CH}")

# %%
# Loss and metrics
def dice_ce_loss(logits, y, alpha=0.5):
    """L = alpha * Dice + (1-alpha) * CE   (Dice averaged over the 3 tumor classes)."""
    ce = F.cross_entropy(logits, y)
    p = logits.float().softmax(1)
    oh = F.one_hot(y, 4).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3)); denom = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    dice = (2 * inter + 1) / (denom + 1)
    return alpha * (1 - dice[1:].mean()) + (1 - alpha) * ce

REGIONS = {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}   # BraTS regions (label 3 = original label 4)

def dice3d(pred, gt):
    """3D Dice per region for one patient volume (pred, gt: (Z,H,W) label maps)."""
    out = {}
    for r, labs in REGIONS.items():
        p, g = np.isin(pred, labs), np.isin(gt, labs)
        s = p.sum() + g.sum()
        out[r] = 1.0 if s == 0 else 2 * (p & g).sum() / s
    return out

@torch.no_grad()
def predict_volume(model, img, bs=32):
    """Predict every slice of a volume and stack -> 3D label map (Z,H,W). This is the 3D reconstruction."""
    model.eval()
    Z = img.shape[1]; preds = []
    for s in range(0, Z, bs):
        x = torch.from_numpy(np.stack([make_input(img, z) for z in range(s, min(Z, s + bs))])).to(dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            preds.append(model(x).argmax(1).cpu().numpy().astype(np.uint8))
    return np.concatenate(preds)

def evaluate(model, cases):
    rows = []
    for c in cases:
        img, seg = load_case(c)
        rows.append({"case": c, **dice3d(predict_volume(model, img), np.asarray(seg))})
    return pd.DataFrame(rows)

# %%
# Training
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
val_cases = splits["val"][:VAL_CASES]
hist, best = [], -1

for ep in range(1, EPOCHS + 1):
    t0 = time.time(); model.train(); tot, n = 0, 0
    for x, y in train_loader():
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            loss = dice_ce_loss(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += loss.item() * len(x); n += len(x)
    sched.step()

    v = evaluate(model, val_cases)[["WT", "TC", "ET"]].mean()
    mean_d = v.mean()
    hist.append({"epoch": ep, "loss": tot / n, **v.to_dict(), "mean": mean_d})
    flag = ""
    if mean_d > best:
        best = mean_d; flag = "  <- saved"
        torch.save({"model": model.state_dict(), "in_ch": IN_CH, "base": BASE_CH, "n_slices": N_SLICES,
                    "modalities": ["t1", "t1ce", "t2", "flair"], "crop": [40, 200, 24, 216],
                    "epoch": ep, "val_dice": v.to_dict()}, f"{OUT}/best_model.pth")
    print(f"Ep {ep:02d} | loss {tot/n:.4f} | val 3D Dice WT {v.WT:.3f} TC {v.TC:.3f} ET {v.ET:.3f} "
          f"| {time.time()-t0:.0f}s{flag}", flush=True)

pd.DataFrame(hist).to_csv(f"{OUT}/history.csv", index=False)

# %%
h = pd.DataFrame(hist)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(h.epoch, h.loss); ax[0].set_title("Training loss (Dice + CE)"); ax[0].set_xlabel("epoch")
for r in ["WT", "TC", "ET"]: ax[1].plot(h.epoch, h[r], label=r)
ax[1].set_title("Validation 3D Dice"); ax[1].set_xlabel("epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/curves.png", dpi=120); plt.show()

# %%
# Test (held-out patients, 3D Dice)
ck = torch.load(f"{OUT}/best_model.pth", map_location=dev)
model.load_state_dict(ck["model"])
print("Best epoch:", ck["epoch"])
test = evaluate(model, splits["test"])
test.to_csv(f"{OUT}/test_results.csv", index=False)
print(f"TEST ({len(test)} patients) - 3D Dice  mean ± std")
for r in ["WT", "TC", "ET"]:
    print(f"  {r}: {test[r].mean():.4f} ± {test[r].std():.4f}")

# %%
# Visual check
cmap = plt.matplotlib.colors.ListedColormap(["none", "red", "yellow", "lime"])
cases = splits["test"][:4]
fig, ax = plt.subplots(len(cases), 3, figsize=(10, 3.3 * len(cases)))
for i, c in enumerate(cases):
    img, seg = load_case(c); pred = predict_volume(model, img)
    z = int(np.argmax((np.asarray(seg) > 0).sum((1, 2))))
    ax[i, 0].imshow(img[3, z], cmap="gray"); ax[i, 0].set_title(f"{c[-3:]}  FLAIR z={z}")
    ax[i, 1].imshow(img[3, z], cmap="gray"); ax[i, 1].imshow(seg[z], cmap=cmap, vmin=0, vmax=3, alpha=.6); ax[i, 1].set_title("Ground truth")
    ax[i, 2].imshow(img[3, z], cmap="gray"); ax[i, 2].imshow(pred[z], cmap=cmap, vmin=0, vmax=3, alpha=.6); ax[i, 2].set_title("2.5D prediction")
    for a in ax[i]: a.axis("off")
plt.suptitle("red = necrotic core, yellow = edema, green = enhancing tumor"); plt.tight_layout()
plt.savefig(f"{OUT}/test_examples.png", dpi=110); plt.show()
