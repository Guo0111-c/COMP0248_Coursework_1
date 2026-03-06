# COMP0248 Coursework 1 - Hand Gesture Detection, Segmentation & Classification

This project implements a **custom PyTorch** model that performs:
- hand **segmentation** (pixel mask),
- hand **detection** (bounding box derived from the predicted mask), and
- gesture **classification** (10 classes).


## 1) Environment (conda base)
```bash
conda activate base

# If torch/torchvision are missing in base, install them for your CUDA version:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

## 2) Dataset
Use the **collated dataset** for training:
```
<data_root>/
  full_data/
    <student_1>/
      G01_call/clip01/rgb, depth, annotation
      ...
```

## 3) Training
```bash
python src/train.py \
  --data_root /path/to/full_data \
  --input_mode rgbd \
  --image_size 240 320 \
  --batch_size 8 \
  --epochs 60 \
  --amp
```

## 4) Evaluation (metrics + qualitative overlays)
```bash
python src/evaluate.py \
  --data_root /path/to/test_data \
  --weights weights/best.pt \
  --input_mode rgbd \
  --image_size 240 320 \
  --split val \
  --output_dir results
```
This reports:
- Detection accuracy @ IoU 0.5 + mean bbox IoU
- Segmentation mean IoU + Dice
- Classification accuracy + macro-F1 + confusion matrix

It also saves overlay images (pred mask + bbox vs GT) to `results/visuals/`.

## 5) Comparative models (baselines)
We compare four settings:
- **RGB + global pooling**
- **Depth + global pooling**
- **RGB-D + global pooling**
- **RGB-D + mask-guided pooling**

Below are reproducible commands that save each model to its own `weights_*` folder and evaluation outputs to `results_*`.

### 5.1 Train baselines
```bash
# RGB baseline (global pooling)
python src/train.py \
  --data_root /path/to/full_data \
  --input_mode rgb \
  --cls_mode global \
  --cls_mask_source pred \
  --image_size 240 320 \
  --batch_size 8 \
  --epochs 60 \
  --amp \
  --weights_dir weights_rgb_global

# Depth baseline (global pooling)
python src/train.py \
  --data_root /path/to/full_data \
  --input_mode depth \
  --cls_mode global \
  --cls_mask_source pred \
  --image_size 240 320 \
  --batch_size 8 \
  --epochs 60 \
  --amp \
  --weights_dir weights_depth_global

# RGB-D baseline (global pooling)
python src/train.py \
  --data_root /path/to/full_data \
  --input_mode rgbd \
  --cls_mode global \
  --cls_mask_source pred \
  --image_size 240 320 \
  --batch_size 8 \
  --epochs 60 \
  --amp \
  --weights_dir weights_rgbd_global

# Proposed model (mask-guided pooling)
python src/train.py \
  --data_root /path/to/full_data \
  --input_mode rgbd \
  --cls_mode mask_guided \
  --cls_mask_source gt \
  --image_size 240 320 \
  --batch_size 8 \
  --epochs 60 \
  --amp \
  --weights_dir weights_rgbd_maskguided
```

### 5.2 Evaluate baselines
```bash
# Evaluate on validation split (clip-level split controlled by splits.json)

python src/evaluate.py \
  --data_root /path/to/full_data \
  --weights weights_rgb_global/best.pt \
  --input_mode rgb \
  --cls_mode global \
  --cls_mask_source pred \
  --image_size 240 320 \
  --split val \
  --output_dir results_rgb_global

python src/evaluate.py \
  --data_root /path/to/full_data \
  --weights weights_depth_global/best.pt \
  --input_mode depth \
  --cls_mode global \
  --cls_mask_source pred \
  --image_size 240 320 \
  --split val \
  --output_dir results_depth_global

python src/evaluate.py \
  --data_root /path/to/full_data \
  --weights weights_rgbd_global/best.pt \
  --input_mode rgbd \
  --cls_mode global \
  --cls_mask_source pred \
  --image_size 240 320 \
  --split val \
  --output_dir results_rgbd_global

python src/evaluate.py \
  --data_root /path/to/full_data \
  --weights weights_rgbd_maskguided/best.pt \
  --input_mode rgbd \
  --cls_mode mask_guided \
  --cls_mask_source gt \
  --image_size 240 320 \
  --split val \
  --output_dir results_rgbd_maskguided
```

To evaluate on the held-out test set, point `--data_root` to `/path/to/test_data` and use `--split all`:
```bash
python src/evaluate.py \
  --data_root /path/to/test_data \
  --weights weights_rgbd_maskguided/best.pt \
  --input_mode rgbd \
  --cls_mode mask_guided \
  --cls_mask_source pred \
  --image_size 240 320 \
  --split all \
  --output_dir results_test_rgbd_maskguided
```

## 6) Generate comparison figures
After you have multiple `results_*` folders, generate plots and summary tables:
```bash
python src/make_figures.py \
  --results_dirs \
    results_rgb_global \
    results_depth_global \
    results_rgbd_global \
    results_rgbd_maskguided \
  --out_dir figures
```



