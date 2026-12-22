# emblem32

Rebuilds an image as a stack of at most 32 shapes from the emblem editor in *Call of
Duty: Black Ops II*, and writes a guide for placing each one by hand.

![Four example pictures, and each one rebuilt by the CPU engine and by the torch engine](docs/images/before-after.png)

*Top: the example images, drawn by a script in this repository. Middle: the CPU engine
with default settings. Bottom: the torch engine, the better of two attempts.*

The editor has a fixed set of shapes, no image import and a limit of 32 layers. That
makes this a small, awkward optimization problem: pick 32 shapes, and for each one a
position, size, angle, color and opacity, so that the stack reads as the picture.

## Try it

Needs Python 3.12 or later. A GPU is optional.

```bash
git clone https://github.com/tukare1009/emblem32
cd emblem32
uv sync
uv run emblem32 examples/images/fox.png -o runs/fox
```

This takes about five minutes on a desktop CPU (Ryzen 7 7700X). For a rough result in
about a minute and a half, add `--res 96 --candidates 500 --refine-passes 1`.

| File | What it is |
|---|---|
| `guide.png`, `steps/` | One card per layer: the shape alone, then the canvas after placing it |
| `template.txt`, `template.json` | The same steps as numbers: shape, position, size, angle, color, opacity |
| `emblem.png` | The finished emblem |
| `comparison.png` | The original, the flattened target and the emblem |
| `simplified.png` | The flattened target alone |
| `attempts/` | Every attempt, when `--best-of` is used |

![The last card of the fox guide](docs/images/step-card.png)

## How it works

1. **Flatten.** The image is reduced to a few solid regions, because 32 flat shapes
   cannot draw a gradient.
2. **Build.** Layers are added one at a time: large shapes first, then features, then
   shading. For any candidate shape the best color has a closed form, so the search
   only explores geometry.
3. **Refine.** Each layer is adjusted again with the rest of the stack in place, and
   all colors are solved together.

![The fox after 2, 5, 9, 14, 20 and 32 layers](docs/images/build-order.png)

There are two engines. The **CPU engine** needs only NumPy, Pillow and OpenCV. The
**torch engine** scores up to 150,000 candidates per layer in batches, then moves all layers
together by gradient descent through a differentiable signed-distance rasterizer. It
can also use pretrained models: DINOv2 and CLIP to judge likeness, and Segment
Anything to find regions.

[docs/method.md](docs/method.md) explains each step and names the prior work.

## The torch engine

Install the PyTorch build for your hardware from
[pytorch.org](https://pytorch.org/get-started/locally/), then this package with pip:

```bash
pip install "emblem32[models] @ git+https://github.com/tukare1009/emblem32"
emblem32 photo.jpg --engine torch --best-of 2
```

- The `models` extra downloads about 1.1 GB from Hugging Face on first use. Use the
  `torch` extra or `--no-models` to go without.
- It was run on an AMD Radeon RX 6950 XT (16 GB) with a ROCm build of PyTorch on
  Windows. NVIDIA cards should work through CUDA but have not been tried.
- `--device cpu` works too, slowly. The automated tests use it.

## Results

RMSE is the pixel error against the flattened target, from 0 to 255, at the working
resolution of 192. Lower is closer.

| Image | CPU engine, defaults | Torch engine, `--best-of 2` |
|---|---:|---:|
| fox | 7.07 | 12.06 |
| lighthouse | 8.43 | 7.20 |
| balloon | 13.26 | 11.92 |
| pear | 5.79 | 6.76 |

```bash
emblem32 examples/images/fox.png -o runs/cpu/fox
emblem32 examples/images/fox.png -o runs/torch/fox --engine torch --best-of 2
```

The CPU runs took four and a half to six minutes each on a Ryzen 7 7700X. The torch
runs took about nine minutes each on an RX 6950 XT, for two attempts. Both used seed 0,
and the pretrained models chose between the torch engine's attempts by likeness, not
RMSE. GPU results vary from run to run: two runs of the fox with the same seed and
`--pool 20000 --survivors 128 --rounds 24 --refine-steps 60` gave 15.10 and 13.65.

The torch engine is not clearly better here. It wins on two of the four images and
clearly loses on the fox, where it spoils an eye. The gradient polish often raises the
RMSE, and the final refinement does not always win that back. The balloon and pear
targets also differ between the engines, because the models guide how those images are
flattened, so their two columns are not strictly comparable.

## Limits

- The target is the flattened image, so RMSE does not say how good an emblem looks.
  Small features that carry a likeness hardly move it.
- The same seed gives the same build on the CPU, given the same library versions. On
  a GPU it does not, because some PyTorch operations are not deterministic there.
- Positions in the template are percentages. The editor shows no numbers, so the step
  images are the practical way to copy a build.
- Shapes and transforms follow bo2emblem.online's copy of the editor. No build in this
  repository has been checked against the game itself.
- Face detection uses OpenCV's frontal-face detector. It misses many faces, and it is
  tested here only with a stand-in, because no pictures of people are kept in this
  repository. `--focus X,Y` marks a spot by hand.
- Use images you have the right to use.

## Credits and licences

- The shape outlines come from [bo2emblem.online](https://bo2emblem.online), an
  independent fan site. **The MIT licence covers the code, not the shape data**; see
  [the data notice](src/emblem32/data/README.md).
- Optional models, downloaded from their publishers and not included here:
  [DINOv2 small](https://huggingface.co/facebook/dinov2-small) and
  [SAM ViT-B](https://huggingface.co/facebook/sam-vit-base), both Apache 2.0, and
  [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), whose
  [code is MIT licensed](https://github.com/openai/CLIP) and whose model page states
  no licence for the weights.
- The face detector's files ship with OpenCV under their own BSD-style licence.

This is an unofficial fan project. It is not affiliated with, endorsed by or sponsored
by Activision, Treyarch or bo2emblem.online. Call of Duty and Black Ops are trademarks
of Activision Publishing, Inc. The tool does not touch the game or its files.

## Development

```bash
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run python examples/make_images.py            # redraw the example images
uv run python examples/make_figures.py runs      # redraw the figures from runs/cpu/fox, ...
```
