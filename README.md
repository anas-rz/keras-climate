# keras_climate

![Keras Climate](https://raw.githubusercontent.com/anas-rz/keras-climate/master/docs/banner.png)

[![PyPI](https://img.shields.io/pypi/v/keras-climate.svg)](https://pypi.org/project/keras-climate/)
[![Tests](https://github.com/anas-rz/keras-climate/actions/workflows/tests.yml/badge.svg)](https://github.com/anas-rz/keras-climate/actions/workflows/tests.yml)
[![Docs](https://img.shields.io/badge/docs-online-indigo.svg)](https://anas-rz.github.io/keras-climate/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anas-rz/keras-climate/blob/master/examples/01_quickstart.ipynb)

**Run well-known climate and Earth-observation models from TensorFlow, JAX
or PyTorch with one line of Keras, using the real pretrained weights.**

Prithvi, ClimaX, FourCastNet, Pangu-Weather, CROMA, Scale-MAE, SegFormer and
more are ported to Keras 3 and checked against their original PyTorch
implementations. Each one is a plain `keras.Model`: you can `fit`, `save` and
deploy it on any backend without rewriting a reference repo first.

```python
from keras_climate.weights.pretrained import prithvi_eo_100m

encoder, report = prithvi_eo_100m()   # IBM–NASA's Prithvi checkpoint, in Keras
```

**[Read the documentation →](https://anas-rz.github.io/keras-climate/)**

---

## The problem this solves

Most climate and Earth-observation models are released as PyTorch research
code. If your stack is Keras, using one has meant:

| What normally stops you | What keras_climate gives you |
|---|---|
| Rewriting the architecture by hand from the paper | **26 architectures**, already built as plain `keras.Model`s |
| Converting checkpoints and hoping the numbers still match | **15 one-line loaders** for real, publicly hosted checkpoints, each returning a conversion report |
| Being tied to one framework | **One codebase on three backends**: TensorFlow, JAX and PyTorch |
| Writing your own satellite-data loaders | **190+ datasets**, plus samplers, transforms and losses (a Keras port of TorchGeo) |
| Losing days to environment setup before you see a result | **Colab notebooks** that run in the browser with nothing to install |

## What you get

- **Foundation models:** Prithvi (v1 100M and v2 300M), Clay, CROMA, AnySat
- **Weather and climate:** FourCastNet, ClimaX, Pangu-Weather, Earthformer, MetNet / MetNet-2, ConvLSTM
- **Remote sensing:** UNet, DeepLabV3+, SegFormer, SatMAE, Scale-MAE, RingMo, SSL4EO-S12, SatCLIP
- **Time-series forecasting:** PatchTST, TimesNet, TFT, DLinear, N-BEATS, Informer, Autoformer
- **Neural operators:** AFNO
- **Data pipeline:** 190+ geospatial datasets, geospatial tile samplers, spectral-index and SAR transforms
- **Porting your own checkpoints:** a generic PyTorch → Keras `WeightConverter`, the mapping rules used for every model above, and a command-line tool

## How the ports are checked

A port is only worth using if it gives the same numbers as the original, so
the project is set up to make that easy to confirm:

- **Every loader returns a report.** It lists each weight that was matched,
  each weight that was missing and each source key that went unused. A
  partly loaded model is never returned silently.
- **Ports are compared against the reference.** Real checkpoints are loaded
  and their outputs compared with the original PyTorch forward pass. The
  AnySat port, for example, matches to about 1e-6. Models with no public
  checkpoint are tested against a synthetic PyTorch reference that uses the
  same architecture.
- **About 1,090 tests run on each of TensorFlow, JAX and PyTorch** in CI on
  every change.
- **Limits are documented.** The
  [coverage table](https://anas-rz.github.io/keras-climate/pretrained-weights/)
  states, model by model, whether a checkpoint is an exact match, a backbone
  only or a stand-in, and which licences restrict use (Pangu-Weather is
  non-commercial only).
- **No lock-in.** You get a standard `keras.Model` and standard
  `.weights.h5` files. Stop using the library and your models still work.

## Try it in about 60 seconds

**Step 1. Install** (and any one Keras backend):

```bash
pip install keras-climate
pip install tensorflow        # or: pip install "jax[cpu]"  /  pip install torch
```

**Step 2. Load a pretrained model:**

```python
from keras_climate.weights.pretrained import unet_carvana

model, report = unet_carvana()      # downloads once, then cached
print(f"{len(report['matched'])} weights loaded from the real checkpoint")
```

**Step 3. Build any architecture from scratch:**

```python
from keras_climate.remote_sensing import UNet
from keras_climate.forecasting import PatchTST

seg = UNet(input_shape=(256, 256, 4), num_classes=5)        # RGB + NIR input
forecaster = PatchTST(seq_len=336, pred_len=96, num_channels=7)

seg.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
# seg.fit(...)   standard Keras from here on
```

## Learn by running it: free Colab notebooks

| Notebook | What you'll do | |
|---|---|---|
| **Quick start** | Build and train a segmentation model and a forecaster from scratch | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anas-rz/keras-climate/blob/master/examples/01_quickstart.ipynb) |
| **Pretrained inference** | Load a real checkpoint and segment your own photo, with no training | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anas-rz/keras-climate/blob/master/examples/02_pretrained_inference.ipynb) |
| **Finetune on Sentinel-2** | Adapt a self-supervised 13-band backbone to EuroSAT land-cover classification | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anas-rz/keras-climate/blob/master/examples/03_finetune_pretrained_model.ipynb) |

## Pretrained checkpoints you can load today

The checkpoints below come from IBM–NASA, NVIDIA, Microsoft, Meta, Huawei,
TorchGeo and the original research teams. keras_climate is an independent
project and is not affiliated with or endorsed by these organisations. It
ports their published weights.

| Domain | Loaders |
|---|---|
| Foundation models | `prithvi_eo_100m`, `prithvi_eo_v2_300m`, `croma_base`, `croma_large`, `anysat_base` |
| Weather and climate | `fourcastnet_backbone`, `climax_1_40625deg`, `pangu_weather_24` |
| Remote sensing | `unet_carvana`, `segformer_b0_ade20k`, `deeplabv3plus_resnet50_imagenet_backbone`, `scalemae_vitlarge_fmow`, `ssl4eo_resnet50_moco`, `satmae_vit_base_mae`, `satclip_location_encoder_resnet18_l10` |

See [Pretrained Weights](https://anas-rz.github.io/keras-climate/pretrained-weights/)
for exactly what each checkpoint covers.

## Contributing

If keras_climate saved you time, you can help the next person who needs it:

- ⭐ **Star the repo.** It helps other researchers find the project.
- 🐛 **Open an issue** when a port, a dataset or the docs get something wrong.
  Reports about numerical mismatches are especially useful.
- 🔌 **Port a model.** The [Weight Porting guide](https://anas-rz.github.io/keras-climate/weight-porting/)
  walks you through writing a mapping, usually a few dozen lines of regex
  rules.

Full documentation: **https://anas-rz.github.io/keras-climate/**
