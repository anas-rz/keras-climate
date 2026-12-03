# Code Examples

Each example is a complete notebook that runs for free in Google Colab, with
nothing to install. If you're new, take them in order: each one takes a few
minutes and builds on the one before. The raw
notebooks live in
[`examples/`](https://github.com/anas-rz/keras-climate/tree/master/examples)
in the repo.

## Categories

- [Getting Started](getting-started.md) (1)
- [Pretrained Models](pretrained-models.md) (1)
- [Finetuning](finetuning.md) (1)

## All Examples

1. [Build and train models from scratch](quickstart.md) — *Getting Started*.
   Build a segmentation model and a forecaster and train them with `model.fit()`.
2. [Run inference with a pretrained UNet](pretrained-inference.md) — *Pretrained Models*.
   Load a real checkpoint and segment your own photo, with no training.
3. [Finetune a pretrained Sentinel-2 backbone on EuroSAT](finetune-pretrained-model.md) — *Finetuning*.
   Use the freeze-then-unfreeze recipe, which works for every pretrained encoder here.
