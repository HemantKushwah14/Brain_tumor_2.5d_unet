# Brain Tumor Segmentation with Clinical Explanation Using a 2.5D Multi-Slice U-Net

A 2D U-Net receives each MRI slice together with its two neighbours (2.5D input), so it gets 3D context at the cost of a 2D model. The slice predictions are stacked back into a 3D tumor mask, which is then measured, located in the brain, explained with Grad-CAM and summarised in a clinical report through a web app.

## Results (BraTS 2020, 56 unseen test patients, 3D Dice)

| Stage | WT | TC | ET |
|---|---|---|---|
| Trained model | 0.902 | 0.796 | 0.748 |
| + test-time augmentation (4 flips) | 0.905 | 0.802 | 0.753 |
| + 3D post-processing | **0.906** | **0.802** | **0.780** |
| Median (final) | 0.929 | 0.906 | 0.859 |

The test-time augmentation and post-processing settings were chosen on the 55 validation patients only (mean Dice 0.822 -> 0.826 -> 0.848) and applied once to the test set.

- Whole-tumor volume vs expert mask: Pearson r = 0.983
- Hemisphere and primary lobe match the expert mask in 56 of 56 test patients
- Grad-CAM (decoder level 3): 51.4% of heatmap energy inside the tumor (16.1% by chance), pointing accuracy 88%
- Reliability flag (< 40% of heat in the tumor): flagged patients TC Dice 0.384 vs 0.826 for the rest

## Figures

| | |
|---|---|
| ![Training curves](results/figures/training_curves.png) | ![Dice per stage](results/figures/dice_per_inference_stage.png) |
| ![Qualitative results](results/figures/qualitative_results.png) | ![Volume agreement](results/figures/volume_agreement.png) |
| ![Grad-CAM good cases](results/gradcam/gradcam_good_cases.png) | ![Grad-CAM energy per layer](results/gradcam/gradcam_energy_per_layer.png) |

## Method

| Step | Details |
|---|---|
| Data | BraTS 2020, 369 patients, split by patient 258 / 55 / 56 (seed 42) |
| Preprocessing | z-score on brain voxels, crop 240×240 -> 160×192, label 4 -> 3 |
| 2.5D input | slices z−1, z, z+1 × T1, T1ce, T2, FLAIR = 12 × 160 × 192 |
| Model | 2D U-Net, 32→64→128→256→512 filters, 3×3 conv + BatchNorm + ReLU, 7.77 M parameters |
| Training | 0.5 Dice + 0.5 cross-entropy, AdamW (lr 1e-3, wd 1e-4), cosine schedule, 25 epochs, batch 16, mixed precision |
| Inference | 4-flip TTA; remove 3D blobs < 4,000 voxels; enhancing tumor < 300 voxels -> core |
| Analysis | volume, diameter, centroid, sphericity, elongation; MNI152 registration + Harvard-Oxford atlas; Grad-CAM; JSON / PDF report |

## Repository layout

```
kaggle/stage1_preprocess.ipynb       Stage 1 as a Kaggle notebook (same code as preprocessing/)
kaggle/stage2_train_2p5d.ipynb       Stage 2 as a Kaggle notebook (same code as training/)
preprocessing/stage1_preprocess.py   Stage 1: BraTS NIfTI -> normalised, cropped .npy volumes + patient split (Kaggle)
training/stage2_train_2p5d.py        Stage 2: train and test the 2.5D U-Net (Kaggle, T4 GPU)
app/app.py                           Streamlit app: segmentation, measurements, location, Grad-CAM, report
app/best_model.pth                   trained model (epoch 24)
results/figures/                     training curves, Dice per inference stage, qualitative results,
                                     volume agreement, MNI registration, 2.5D input, MRI sequences
results/gradcam/                     Grad-CAM good and failure cases, layer comparison, energy per layer
results/report/                      sample clinical report (test patient 004)
results/metrics/                     per-patient test Dice, training history, Grad-CAM metrics, inference settings
docs/                                final report (PDF) and presentation
```

The `kaggle/` notebooks can be imported directly into Kaggle (File -> Import Notebook); the `.py` files hold the same code in percent format (`# %%` cells). `results/metrics/test_results_trained_model.csv` holds the per-patient Dice of the trained model before TTA and post-processing.

## Run the web app

```bash
pip install -r requirements.txt
cd app
streamlit run app.py
```

Upload the four sequences of one patient (T1, T1ce, T2, FLAIR, NIfTI). Internet is needed once, the first time, to download the brain atlas.

## Reproduce training

1. Kaggle notebook with the BraTS 2020 dataset attached -> run `kaggle/stage1_preprocess.ipynb` (writes `/kaggle/working/prep`).
2. New notebook with that output attached as input and a GPU -> run `kaggle/stage2_train_2p5d.ipynb` (writes `best_model.pth`, `history.csv`, `test_results.csv`).

## Dataset

BraTS 2020 (Multimodal Brain Tumor Segmentation Challenge). The data is not included in this repository; download it from the official challenge page or Kaggle.

## Disclaimer

Research and course project only. Not a medical device; every result must be verified by a radiologist.
