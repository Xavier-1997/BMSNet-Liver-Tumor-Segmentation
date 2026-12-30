# BMSNet: Boundary-Guided Multi-Scale Network

This is a runnable PyTorch baseline implementation of the method in the supplied
Method section. It includes BMFE, BGFF, HRL, a 2D U-Net encoder-decoder,
NIfTI slice loading, training, validation, and volume inference.

## 1. Environment

```bash
conda create -n bmsnet python=3.10 -y
conda activate bmsnet
pip install -r requirements.txt
```

Install the PyTorch build appropriate for your CUDA version from the official
PyTorch installation selector if GPU training is required.

## 2. Dataset layout

The loader expects paired NIfTI files:

```text
LiTS/
  images/
    volume-0.nii
    volume-1.nii
  labels/
    segmentation-0.nii
    segmentation-1.nii
```

`.nii.gz` is also supported. The default target is label value `2` (tumor);
all other labels are treated as background. Confirm this against your
annotation convention before training.

The default CT window is center 50, width 400. The loader treats the third
array dimension as the axial slice dimension and requires image/mask arrays
to have identical shapes. If your NIfTI orientation or naming differs, adapt
`datasets/lits.py`.

## 3. Train

Run from the project root:

```bash
python train.py --data /path/to/LiTS --epochs 150 --batch-size 8 --amp
```

Checkpoints are written to `runs/bmsnet/best.pth` and `last.pth`.
The validation split is made at the **volume level**, avoiding slice-level
leakage between train and validation.

## 4. Inference

```bash
python infer.py \
  --image /path/to/volume-1.nii.gz \
  --checkpoint runs/bmsnet/best.pth \
  --output prediction-1.nii.gz
```

## 5. Method-to-code mapping

- **BMFE** (`models/blocks.py`): parallel convolution/dilated-convolution
  branches; boundary prediction; concatenated multi-scale context; scale
  softmax; weighted feature aggregation and residual projection.
- **BGFF** (`models/blocks.py`): decoder boundary response modulates decoder
  features using `D' = D + alpha * (D * sigmoid(boundary_logits))`.
- **HRL** (`losses.py`): correct-class probability `P_t`, detached difficulty
  `1-P_t`, per-image normalized weights clipped to `[0.5, 2.0]`, and weighted
  negative log likelihood.
- **Overall objective** (`losses.py`): Dice + BCE + boundary BCE + HRL.

## 6. Important implementation notes

1. This code is a faithful engineering interpretation of the supplied method,
   not a claim of reproducing results from a particular paper implementation.
2. The method text does not specify the exact backbone depth, channel widths,
   branch dilation rates, optimizer, augmentation, or loss coefficients.
   Sensible defaults are provided and should be selected by validation.
3. The supplied method defines boundary supervision for a boundary map. Here,
   all BMFE/BGFF boundary heads are supervised against the same morphological
   target and their BCE losses are averaged.
4. For medical experiments, split by patient/volume, preserve a held-out test
   set, and report patient-level evaluation in addition to slice-level checks.
5. The starter loader uses a simple fixed CT window and no resampling. For
   multi-center reproducibility, document orientation, spacing, resampling,
   intensity preprocessing, and patient split protocol.
