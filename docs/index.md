# keras_climate

**Run well-known climate and Earth-observation models from TensorFlow, JAX
or PyTorch with one line of Keras, using the real pretrained weights.**

Prithvi, ClimaX, FourCastNet, Pangu-Weather, CROMA, Scale-MAE, SegFormer and
more are ported to Keras 3 and checked against their original PyTorch
implementations. Each one is a plain `keras.Model`, with no custom training
loop imposed. They work with `model.fit(...)`, custom losses and
distribution strategies like any other Keras model.

```python
from keras_climate.weights.pretrained import prithvi_eo_100m

encoder, report = prithvi_eo_100m()   # IBM–NASA's Prithvi checkpoint, in Keras
```

[Try it free in Colab](https://colab.research.google.com/github/anas-rz/keras-climate/blob/master/examples/01_quickstart.ipynb){ .md-button .md-button--primary }
[60-second Quick Start](quickstart.md){ .md-button }

---

## Why keras_climate

| What normally stops you | What keras_climate gives you |
|---|---|
| Rewriting the architecture by hand from the paper | **26 architectures**, already built as plain `keras.Model`s |
| Converting checkpoints and hoping the numbers still match | **15 one-line loaders** for real, publicly hosted checkpoints, each returning a conversion report |
| Being tied to one framework | **One codebase on three backends**: TensorFlow, JAX and PyTorch |
| Writing your own satellite-data loaders | **190+ datasets**, plus samplers, transforms and losses (a Keras port of TorchGeo) |
| Losing days to environment setup before you see a result | **Colab notebooks** that run in the browser with nothing to install |

## What's included

| Family | Models | Guide |
|---|---|---|
| Foundation models | Prithvi (v1 and v2), Clay, CROMA, AnySat | [Foundation Models](models/foundation.md) |
| Weather and climate | FourCastNet, ClimaX, Pangu-Weather, Earthformer, MetNet / MetNet-2, ConvLSTM | [Weather](models/weather.md) |
| Remote sensing | UNet, DeepLabV3+, SegFormer, SatMAE, Scale-MAE, RingMo, SSL4EO-S12, SatCLIP | [Remote Sensing](models/remote-sensing.md) |
| Time-series forecasting | PatchTST, TimesNet, TFT, DLinear, N-BEATS, Informer, Autoformer | [Forecasting](models/forecasting.md) |
| Neural operators | AFNO | [Neural Operators](models/operators.md) |
| Data | 190+ datasets, geospatial samplers, transforms, losses | [Data](models/data.md) |
| Porting your own checkpoints | Generic PyTorch → Keras `WeightConverter`, mappings and a CLI | [Weight Porting](weight-porting.md) |

## How the ports are checked

!!! success "Checks you can run yourself"
    - **Every loader returns a report.** It lists each weight that was
      matched, each weight that was missing and each source key that went
      unused. A partly loaded model is never returned silently.
    - **Ports are compared against the reference.** Real checkpoints are
      loaded and their outputs compared with the original PyTorch forward
      pass. The AnySat port, for example, matches to about 1e-6. Models with
      no public checkpoint are tested against a synthetic PyTorch reference
      that uses the same architecture.
    - **About 1,090 tests run on each of TensorFlow, JAX and PyTorch** in CI
      on every change.
    - **Limits are documented.** The
      [coverage table](pretrained-weights.md#coverage) states, model by
      model, whether a checkpoint is an exact match, a backbone only or a
      stand-in, and which licences restrict use.
    - **No lock-in.** You get a standard `keras.Model` and standard
      `.weights.h5` files. Stop using the library and your models still
      work.

## Start here

Pick the step that fits how much time you have. Each one builds on the one
before.

1. **Under a minute:** open the
   [quick start notebook in Colab](https://colab.research.google.com/github/anas-rz/keras-climate/blob/master/examples/01_quickstart.ipynb)
   and press *Run all*. Nothing to install.
2. **About 5 minutes:** [load a real pretrained checkpoint](examples/pretrained-inference.md)
   and run inference, with no training.
3. **About 15 minutes:** [finetune a Sentinel-2 backbone on EuroSAT](examples/finetune-pretrained-model.md)
   using the freeze-then-unfreeze recipe, which also works for every
   encoder in [Pretrained Weights](pretrained-weights.md).
4. **When you need it:** [port your own checkpoint](weight-porting.md) with
   the same tooling used for every model here.

## Installation

```bash
pip install keras-climate
```

Then install a Keras 3 backend of your choice:

```bash
pip install tensorflow      # or
pip install "jax[cpu]"      # or
pip install torch
```

## Package structure

```
keras_climate
├── remote_sensing        pixel-wise segmentation / classification of imagery
├── forecasting           multivariate time-series forecasting
├── weather               spatiotemporal nowcasting / weather models
├── foundation            large pretrained Earth-observation foundation models
├── operators             neural operator learning (PDE surrogate modeling)
├── datasets/             Keras port of torchgeo.datasets (190+ concrete datasets)
├── samplers/             Keras port of torchgeo.samplers (geospatial tile sampling)
├── transforms/           Keras port of torchgeo.transforms (band indices, SAR, ...)
├── losses/               Keras port of torchgeo.losses (ELECTS, QR/RQ)
├── utils/layers.py       shared building blocks (attention, patch embed, conv blocks)
└── weights/              generic PyTorch -> Keras weight-porting framework
    ├── converter.py        WeightConverter, transpose inference, checkpoint loaders
    ├── mappings/           example / reusable name-mapping rule sets
    ├── pretrained.py       timm-style loaders for real, publicly-hosted checkpoints
    └── port_weights.py     CLI entry point + per-model registry
```

!!! note "About the checkpoints"
    The pretrained checkpoints come from IBM–NASA, NVIDIA, Microsoft, Meta,
    Huawei, TorchGeo and the original research teams. keras_climate is an
    independent project and is not affiliated with or endorsed by these
    organisations. It ports their published weights, under their original
    licences.

## Help the project grow

If keras_climate saved you time, you can help the next person who needs it.
[Star the repo](https://github.com/anas-rz/keras-climate), open an
[issue](https://github.com/anas-rz/keras-climate/issues) when a port gives
the wrong numbers, or [port a model](weight-porting.md#adding-a-new-mapping)
yourself. A mapping is usually a few dozen lines of regex rules.
