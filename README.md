<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.png">
    <img src="docs/images/hero-light.png" alt="simply-blur-detector: Is it blurry? A small Keras CNN, trained on pictures blurred with blur-generator, against the classic Laplacian variance, window by window, in your browser. Commands: docker compose up, natlee.github.io/simply-blur-detector. Flow: data, blur-generator, train, ONNX, browser. The picture is the web demo's heat map on the project's cover picture, a girl in a straw hat looking through a magnifying glass in a flower garden, whose right half was blurred: the left half is marked sharp, the right half blurry.">
  </picture>
</p>

<p align="center">
  <a href="https://natlee.github.io/simply-blur-detector/"><img src="https://img.shields.io/badge/demo-try%20it%20in%20your%20browser-c9f24b?labelColor=0d0e11" alt="Live demo"></a>
  <a href="https://github.com/NatLee/simply-blur-detector/actions/workflows/ci.yml"><img src="https://github.com/NatLee/simply-blur-detector/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/NatLee/simply-blur-detector/actions/workflows/pages.yml"><img src="https://github.com/NatLee/simply-blur-detector/actions/workflows/pages.yml/badge.svg" alt="Pages"></a>
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab" alt="Python 3.10 to 3.13">
  <img src="https://img.shields.io/badge/TensorFlow-2.21%20%C2%B7%20Keras%203-ff6f00" alt="TensorFlow 2.21, Keras 3">
  <img src="https://img.shields.io/badge/docker-amd64%20%7C%20arm64-2496ed" alt="Docker image for amd64 and arm64">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/NatLee/simply-blur-detector" alt="License: MIT"></a>
</p>

A small neural network that tells sharp pictures from blurry ones. You train it on a folder of sharp pictures: [blur-generator](https://github.com/NatLee/blur-generator) makes a blurred copy of each one, and the network learns the difference.

It is for anyone who needs to tell blurry photos from sharp ones, or to see a complete image classifier from data to browser. The easiest way in is the **[web demo](https://natlee.github.io/simply-blur-detector/)**: drop a picture and see the verdict, without uploading anything.

## Screenshots

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/images/demo-light.png"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/gallery/demo-dark.webp"><img src="docs/images/gallery/demo-light.webp" alt="The web demo on its sample picture Seaside ride: the picture with the heat map over it, a dial with the probability that the picture is blurry, the Laplacian variance with its threshold, and the sample pictures" width="100%"></picture></a>
      <br><b>The web demo</b><br>The network's verdict and the classic Laplacian variance, side by side
    </td>
    <td width="50%" valign="top">
      <a href="docs/images/demo-lens.png"><img src="docs/images/demo-lens.png" alt="A 4 by 4 grid of the demo picture, a hillside harbour town, with a lens blur that grows from the top left to the bottom right; each tile is labelled Clear or Blur with the probability of blur" width="100%"></a>
      <br><b>More blur, tile by tile</b><br>The comparison figure that <code>predict</code> draws; each tile has its P(blur)
    </td>
  </tr>
</table>

## What you get

| Feature | What it does |
|---|---|
| **Pictures to start with** | 120 illustrations of the project's own and their blurred copies, ready to train on |
| **Your own data** | Drop in sharp pictures; lens, Gaussian or motion blur is added for you |
| **A small network** | About 100k weights; it got 39 of the 40 test pictures right in a local run |
| **Heat map** | See which part of a picture is blurry, window by window |
| **Command line and Python** | Generate, train, predict and export with one command each, or import the package |
| **Runs in the browser** | Exported to ONNX, so your pictures never leave your computer |
| **x86 and ARM** | One Docker image for both, with an optional NVIDIA GPU service |

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) with Compose.

```bash
git clone https://github.com/NatLee/simply-blur-detector.git
cd simply-blur-detector
docker compose up
```

This trains the network for 5 epochs on the pictures in `data/`, saves it to `model/model.h5` and draws `outputs/results.png`. Then ask it about a picture:

```bash
docker compose run --rm detector predict --img_path=/data/demo.png
```

(In Git Bash on Windows, put `MSYS_NO_PATHCONV=1` in front.) Next: [train on your own pictures](docs/usage.md#train-on-your-own-pictures).

## Documentation

| Document | What's in it |
|---|---|
| [Usage](docs/usage.md) | All commands, training on your own pictures, the Python API, GPU |
| [How it works](docs/how-it-works.md) | From pictures to model to browser, the training pictures, and how models trained on other data compare |
| [The web demo](docs/web-demo.md) | What it shows, how it is built and published, running it yourself |
| [Development](docs/development.md) | Tests and project layout |
| [Training data](data/README.md) | What is in the `data` folder |

## License

[MIT](LICENSE) © 2023 Nat Lee, for the code and for the pictures: the training and test pictures, the
web demo's samples, the demo picture, the cover and the screenshots.

## Author

Nat Lee
