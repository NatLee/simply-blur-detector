[Back to the README](../README.md)

# Usage

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) with Compose. The same image builds on x86-64
and on ARM64 (Apple silicon included).

```bash
git clone https://github.com/NatLee/simply-blur-detector.git
cd simply-blur-detector
docker compose up
```

`docker compose up` trains the network on the pictures in `data/` ([what they are](../data/README.md)) for
5 epochs, saves it to `model/model.h5` and draws `outputs/results.png`. If `model/model.h5` already
exists, training continues from it. Five epochs is a quick first run; the web demo's model trains for
longer and with crops, see [The web demo](web-demo.md#the-web-demo). To run every step from scratch (new blurred
copies, a new model, the figure and the web demo's model):

```bash
./scripts/fast-run.sh        # Windows: scripts\fast-run.bat
```

## Commands

Inside the container the command line is `blur-detector`; with Compose, put
`docker compose run --rm detector` in front. `blur-detector <command> --help` lists every flag.

| Command | What it does |
|---|---|
| `draw` | Draws a data set of cartoon scenes from code, which needs nothing but the package (the tests use it): 60 training and 20 test scenes plus a `demo.png`. Give it a folder of its own, such as `--data_path=/data/drawn`; `--seed` picks other scenes, `--train` / `--test` change the counts. |
| `generate` | Writes a blurred copy of every picture in `data/{train,test}/nonblur` to the `blur` folder next to it: a lens, Gaussian or motion blur of random strength (`--seed` makes it repeatable; the copies in the repository are `--seed=1`). |
| `train` | Trains on `data/{train,test}/{blur,nonblur}` and saves `model/model.h5`. `--epochs` (5), `--crops=N` (also train on N random crops of every picture, for the heat map), `--seed`, `--model_path=None` to start over. |
| `predict` | Prints P(blur) of one picture, then blurs it more and more and draws a 4 × 4 grid of predictions. `--img_path`, `--blur_mode` (`lens`, `gaussian`, `motion`), `--save_fig_path`. |
| `export` | Exports the model for the web demo: an ONNX file checked against Keras, and a model card with the accuracy and package versions. |
| `run` | Trains, saves and draws the figure in one go: the default command, with the same flags as the old `main.py` (`--train_model`, `--save_model`, `--demo`, `--demo_img_path`, `--demo_blur_mode`, ...). |

Paths are inside the container, where Compose mounts `./data` on `/data`, `./model` on `/model`,
`./outputs` on `/outputs` (the working folder) and `src/web/public` on `/web`. In Git Bash on Windows,
put `MSYS_NO_PATHCONV=1` in front of commands with such paths, otherwise Git Bash turns `/web/...` into
a Windows path (PowerShell and cmd leave them alone).

For example, ask the model about the demo picture (`data/demo.png`, a hillside harbour town, the same
picture as the web demo's Harbour town):

```console
$ docker compose run --rm detector predict --img_path=/data/demo.png --blur_mode=lens --save_fig_path=/outputs/demo-lens.png
INFO | Blur Detection Model Loaded.
INFO | /data/demo.png: Clear (P(blur) = 0.001)
INFO | tile 0,0: Clear (P(blur) = 0.068)
...
INFO | Saved the comparison figure to /outputs/demo-lens.png
0.0005603581666946411
```

The last line is the return value, P(blur), so a script can use it (log lines shortened here).

<p align="center">
  <img src="images/demo-lens.png" alt="A 4 by 4 grid of the demo picture, a hillside harbour town, the same picture as the web demo's Harbour town, with a lens blur that grows from the top left to the bottom right; each tile is labelled Clear or Blur with the probability of blur" width="440">
</p>

## Train on your own pictures

Put sharp pictures (`.png`, `.jpg`, `.jpeg`) in `data/train/nonblur` and `data/test/nonblur` (next to the
repository's pictures, or instead of them), then let blur-generator make the blurry half and train:

```text
data
├── train
│   ├── nonblur   your sharp pictures
│   └── blur      written by `generate`
└── test
    ├── nonblur
    └── blur
```

```bash
docker compose run --rm detector generate
docker compose run --rm detector train --model_path=None --epochs=20 --crops=2
docker compose run --rm detector export
```

Training reads only the pictures directly in those four folders, so `data/demo.png` (the default picture
of `run` and `predict`), `data/pictures.json`, `data/README.md` and other folders can sit next to them.

## Use it from Python

```python
from blur_detection import DetectionModel, get_data, prepare_image, predict_blur_img
from blur_detection.images import read_image

detector = DetectionModel()                      # untrained; DetectionModel('/model/model.h5') loads one
train_ds, test_ds = get_data('/data')            # tf.data datasets of prepared pictures
detector.train(train_ds, test_ds, epochs=5)
detector.save('/model/model.h5')                 # .h5 or .keras

probabilities, labels = detector.predict(prepare_image(read_image('/data/demo.png')))
print(labels[0], float(probabilities[0][1]))     # e.g. "Clear 2.49e-05" after this short training

predict_blur_img(detector, '/data/demo.png', blur_mode='lens', save_fig_path='/outputs/results.png')
```

`DetectionModel` also loads `.h5` weight files saved by the original TensorFlow 2.7 version of this
project.

## GPU

On a Linux machine with an NVIDIA GPU and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/), the
`detector-gpu` service builds the image with TensorFlow's CUDA libraries and hands the GPU to it:

```bash
docker compose run --rm detector-gpu train
```
