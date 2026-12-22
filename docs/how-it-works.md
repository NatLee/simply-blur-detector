[Back to the README](../README.md)

# How it works

## How it works

```mermaid
flowchart TB
  own["or your own pictures"] -.-> sharp
  sharp["Sharp pictures<br/>data/*/nonblur<br/>120 in the repository"] -->|"blur-detector generate"| bg["blur-generator<br/>lens · Gaussian · motion"]
  bg --> blurred["Blurred copies<br/>data/*/blur"]
  sharp --> train
  blurred --> train["blur-detector train<br/>Keras CNN"]
  train --> model["model/model.h5"]
  model -->|"blur-detector predict"| figure["Comparison figure<br/>outputs/results.png"]
  model -->|"blur-detector export"| onnx["ONNX model + model card<br/>src/web/public/model"]
  onnx --> web["Web demo<br/>ONNX Runtime Web on GitHub Pages"]
```

Every picture is prepared the same way for training, prediction and the web demo: each colour
channel's histogram is equalized, the picture is resized to 256 × 256 and scaled to 0–1. The network is
three convolution + max-pooling blocks and two dense layers (about 100k weights); it answers with the
probability of "Clear" and "Blur".

## The training pictures

The training pictures are 120 of this project's own illustrations, drawn in an anime style: people,
landscapes, rooms, food, animals, towns, machines, plants and night scenes, from thick outlines with flat
colours to very fine line work. 100 are for training and 20 for testing, each with a blurred copy.
[`data/README.md`](../data/README.md) explains the folder, and `data/pictures.json` lists every picture
of the project (these, the demo picture, the web demo's five and the cover) with its size and checksum.

How models trained on each data set do on the test pictures (40 each: 20 sharp, 20 blurred), with the
web demo's settings:

| Model trained on | Its own test pictures | This repository's test pictures |
|---|---|---|
| these pictures | 39 / 40, windows 94.7% | (the same) |
| anime pictures from Danbooru (the published model of 2026-11-04) | 35 / 40, windows 92.1% | 35 / 40, windows 98.8% |
| cartoon scenes drawn by code (`draw`) | 40 / 40, windows 86.2% | 34 / 40, windows 68.3% |

History: until November 2026 the folder held character art from *Blue Archive* (licence unclear), then
cartoon scenes drawn by code (`blur-detector draw` still makes those), then a list of anime pictures
from Danbooru that a `fetch` command downloaded.
