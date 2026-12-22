[Back to the README](../README.md)

# The web demo

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/demo-dark.png">
    <img src="images/demo-light.png" alt="The web demo on its sample picture Seaside ride: the picture with the CNN heat map over it, a dial with the probability that the picture is blurry, the Laplacian variance on a log scale with its threshold, and the cards of the sample pictures." width="820">
  </picture>
</p>

The demo runs the same network with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), so
your pictures never leave the browser. It opens with one of its five sample pictures, or the one a
`#sample=<file>` link names, and shows:

- the CNN's P(blur) for the whole picture, and the Laplacian variance (a blur score that needs no
  training: low variance means few sharp edges) with an adjustable threshold;
- a heat map from either detector over square windows half as wide as the picture's shorter side
  (the smallest crop the network saw in training);
- a stress test that blurs the picture step by step and plots how both scores react.

The sample pictures are in [`src/web/public/samples`](../src/web/public/samples), listed in
`samples.json`; they are not among the training pictures. When that list cannot be read, the page says
so and asks you to drop, paste or choose a picture of your own; the detectors, the heat map and the
stress test all work with it.

GitHub Actions builds it ([`pages.yml`](../.github/workflows/pages.yml)): it trains the network on the
pictures in `data/` (EPOCHS, CROPS and SEED at the top of the workflow), exports it, refuses to publish a
model that gets fewer than 85% of the test pictures right, checks in Node.js that the page's JavaScript
gives the same P(blur) as Python for `data/demo.png`, runs the page in Chrome, and deploys
`src/web/public`. The model card at the bottom of the page links to the run that trained it.

The 85% threshold (`PUBLISH_MIN_TEST_ACCURACY` in
[`config.py`](../src/detector/blur_detection/config.py), counted in whole pictures: 34 of 40) was 90% until
the project owner lowered it on 2026-11-04, for the anime pictures the model was trained on then. The
model trained on the pictures in the repository now clears it easily (39 of 40 in a local run).

To try the page on your own machine, export a model and serve the folder:

```bash
docker compose run --rm detector export
docker compose run --rm -p 8000:8000 --entrypoint python detector -m http.server 8000 -d /web
# open http://localhost:8000
```
