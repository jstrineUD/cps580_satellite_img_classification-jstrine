# Project brief: ConvNeXt satellite image classifier (CPS 580 final project)

## Goal
Build an image classifier for EuroSAT land-cover patches (10 classes, 64×64 Sentinel-2 RGB) using ConvNeXt, then show an improvement over the baseline. The results go into a 4–5 page IEEE-style paper, so every number must be reproducible and saved.

## What to build
1. **Baseline.** ConvNeXt-Tiny, pretrained on ImageNet (via `timm` or `torchvision`), fine-tuned on EuroSAT RGB. Inputs are upsampled from 64×64 to 224×224 to match the pretrained weights.
2. **Improvement.** A resolution-aware ConvNeXt-Tiny. Replace the aggressive 4×4 patchify stem with a gentler multi-stage embedding, inspired by Conv2NeXt (Feng et al., 2022). Keep the pretrained weights for the remaining stages. Train it on the same split as the baseline.
3. **Evaluation.** For both models, report accuracy, macro precision, recall and F1, a confusion matrix, parameter count, and training time. Use a fixed, stratified 80/20 train/test split (as in Helber et al., 2019) and a fixed random seed.

## Reference numbers to compare against (EuroSAT)
- ResNet-50 fine-tuned: 98.57% (Helber et al., 2019)
- Hybrid CNN–Transformer: 98.36% (Khlifi et al., 2026)
- EfficientViT-M2: 98.76%; MobileViTV2: 99.09% (Le et al., 2026)

## Constraints
- Runs on a single consumer GPU on the user's PC. Keep batch size and memory modest, and use mixed precision.
- Python + PyTorch. Prefer well-known libraries (`timm`, `torchvision`, `scikit-learn`, `matplotlib`).
- The dataset is downloaded by the code (torchvision `EuroSAT` or the official source), not committed.
- Keep the code simple and readable. This is a course project, not a framework.

## Outputs expected
- Training and evaluation scripts that can be run for either model with a single flag.
- Saved checkpoints, a metrics file (JSON/CSV) for each run, and figures (training curves, confusion matrices) ready for the paper.
- A short README explaining how to reproduce each result.

## Working style
- Ask before large downloads or installing system-level software.
- Do a quick smoke test (a few batches) before any long training run.
- Never invent results. Report only what was actually run.

## Optional extras, if time allows
Grad-CAM visualizations, a from-scratch vs pretrained comparison, and accuracy vs training-set size.
