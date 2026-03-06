# COMP0248 Coursework 1 - Hand Gesture Detection, Segmentation & Classification

This project implements a **custom PyTorch** model that performs:
- hand **segmentation** (pixel mask),
- hand **detection** (bounding box derived from the predicted mask), and
- gesture **classification** (10 classes).

It follows the coursework rules (custom model, custom training loop, custom evaluation).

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



