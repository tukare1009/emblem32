# emblem32

Turns a picture into an emblem of at most 32 shapes from the emblem editor in *Call of
Duty: Black Ops II*, and writes a guide for placing each shape by hand.

![Eight pictures, and the emblem made from each](docs/images/flat-examples.png)

*Eight of the better results, with the [subject finder](#photographs) and otherwise default
settings, and nothing marked by hand. [All 35](benchmark/README.md#results), good and bad.*

The editor has a fixed set of shapes, no image import and a limit of 32 layers. So the
tool does not chase the closest pixels. It first decides what the drawing is, a few flat
parts in a few colors with the features kept before the background, and then covers those
parts with as few shapes as will do.

## Try it

Needs Python 3.12 or later. It runs on the CPU.

```bash
git clone https://github.com/tukare1009/emblem32
cd emblem32
uv sync
uv run emblem32 app
```

The app opens in your browser. Drop in a picture, and half of it turns into a draft that
follows every change you make. Crop it, tap what must be kept, and watch the emblem being
built. Then take any layer in your hand to move, size or turn it, change colors, and follow
the guide, which shows each move before you make it.

![The app, from a painting to the guide. The waiting is cut out](docs/images/app.webp)

*Mona Lisa in the art style. The build is shown faster than it is: it took a minute and a half.*

![The guide on a phone, in the dark and the light theme](docs/images/app-phone.webp)

To have the guide on a phone next to the television, press *phone* and scan the code. That
opens the app to your home network until you close it again; until then it listens on this
computer only. Pictures are kept in `~/.emblem32` and go nowhere else, except to a phone you
let in.
[docs/ui.md](docs/ui.md) says how it was designed.

Or from the command line:

```bash
uv run emblem32 examples/images/fox.png -o runs/fox
```

A build takes about 30 seconds on a desktop CPU (Ryzen 7 7700X), longer when it is busy.
`--effort quick` is a rougher look in about five. The very first run also compiles the
search, which takes a minute or two, once.

| File | What it is |
|---|---|
| `guide.html` | The guide as one page: every layer with the shape, color, size, turn and place |
| `guide.txt` | The same steps as text |
| `emblem.png`, `emblem.svg` | The finished emblem |
| `sheet.png` | The flat drawing it was built from |
| `layers.json` | The layers as numbers |

### Photographs

Fetch the finder first, or most photographs come out badly. It is a few small models that find
the subject and the parts of a face: a 25 MB download from the
[rembg](https://github.com/danielgatis/rembg) project and from Google's
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker), needed once.
After that everything runs offline, and no picture leaves the computer. In the app, press *fetch the finder*.

```bash
uv run emblem32 photo.jpg -o runs/photo --fetch-finder
```

### Faces

A person's face is found by itself and drawn part by part. There are two more styles
for faces. *Cartoon* draws whole, plain parts and larger features; it does best with a photograph
from the front, with the hair and the shoulders in it. *Art* is light and shadow in the colors of a
poster.

```bash
uv run emblem32 portrait.jpg -o runs/portrait --style cartoon
uv run emblem32 portrait.jpg -o runs/portrait --style art --palette ember
```

![Two paintings, each with its emblem in the clean style and in the cartoon style](docs/images/cartoon-style.png)

*Waldmüller's Countess Széchenyi and Jarvis's Benjamin Rouse: the painting, the clean style, the
cartoon style. These two came out well. Hats, wigs and heads turned far to the side often do not.*

![Two paintings, their emblems in the clean style, and the art style in all four palettes](docs/images/art-style.png)

*Vermeer's Girl with a Pearl Earring and Leonardo's Mona Lisa: the painting, the clean style, then the
art style as ember and orchid, and as harbor and moss.*

The palettes of the art style are `ember`, `harbor`, `orchid` and `moss`; in the app, a finished emblem changes
from one to another at a press. For the art style, crop close to the face. A mustache is
found by itself; `--mustache` and `--no-mustache` overrule that, since a thin or white one can be
missed. The art style takes a minute or two.

### The guide

The game shows a 10 by 10 grid and no numbers, so the guide gives lengths in grid cells
from the center lines. Every value in it is one the emblem was built from.

## When the result is not what you wanted

| Option | Use it when |
|---|---|
| `--seed 1`, `2`, ... | It is nearly right. Same settings, other shapes: a notch here may be gone there. Give each its own `-o` folder. In the app, press *build another version* and drag the line between the two |
| `--focus X,Y` | A small thing was lost. What lies there is kept, whatever it costs. In percent; repeatable |
| `--detail 0` to `1` | It is too busy, or too bare |
| `--colors N`, `--layers N` | You want fewer |
| `--subject L,T,R,B` | The wrong thing was cut out of a photograph |
| `--halves match` or `free` | The two halves should mirror each other, or should not. A face has its own rules, so this and `--detail` do nothing for one |
| `--kind face`, `photo`, `drawing` or `scene` | It took the picture for something else. In the app, press the right one next to the finished emblem |

What works best is one subject, from the front or the side, with bold shapes and clear
edges. Fur, crowds and small print do not survive in 32 shapes.

## How it works

1. **Sheet.** A drawing is reduced to its flat parts and its drawn lines. In a photograph
   the subject is found first, then reduced to a few tones. What matters least is given up
   until the rest should fit in the layers.
2. **Cover.** Many searches run side by side, each adding, removing and moving shapes.
   Layers are opaque and colors are fixed, so a try is cheap. Every layer has a price, and
   mirrored parts are placed as one decision.
3. **Settle.** Places, sizes and turns are rounded to what a person can follow, and the
   emblem is checked again with the rounded values.

[docs/method.md](docs/method.md) explains each step. [docs/decisions.md](docs/decisions.md)
says why, and what was tried and dropped.

## How good is it

On [35 benchmark pictures](benchmark/README.md) the emblems, built with the subject finder, were
compared blind with those of the first version's CPU engine. Nine of the pictures were held out
until the end. The judge was a language model shown unlabeled pairs, not a person.

| | New one looks more drawn | New one preferred for use |
|---|---|---|
| 26 pictures used while building it | 26 | 25 |
| 9 held out | 8 | 7, and 1 tie |

It does best on drawings and on faces seen from the front. It is weak on animals seen whole or
from the side, on paintings and on engravings. [docs/status.md](docs/status.md) lists what is
still wrong.

## The older engines

`--engine cpu` and `--engine torch` are the first version of this project. They lower the
pixel error against a flattened copy of the picture, with translucent layers, and write
`guide.png`, `template.txt` and `steps/`. They remain for comparison, and
[docs/method.md](docs/method.md) describes them.

- The CPU engine takes about five minutes of processor time a picture, on one thread.
- The torch engine needs the PyTorch build for your hardware from
  [pytorch.org](https://pytorch.org/get-started/locally/), then
  `pip install "emblem32[models] @ git+https://github.com/tukare1009/emblem32"`. The
  `models` extra downloads about 1.1 GB from Hugging Face on first use; use the `torch`
  extra or `--no-models` to go without. It was run on an AMD Radeon RX 6950 XT with a
  ROCm build on Windows. NVIDIA cards should work but have not been tried.

## Limits

- No emblem in this repository has been placed in the game itself. Shapes and transforms
  follow bo2emblem.online's copy of the editor.
- The same seed gives the same emblem on the same library versions.
- It knows nothing about what it draws. Eyes are found as a pair of small marks on an
  even subject, and it misses some, which is what `--focus` is for.
- Use pictures you have the right to use.

## Credits and licences

- The shape outlines come from [bo2emblem.online](https://bo2emblem.online), an
  independent fan site. **The MIT licence covers the code, not the shape data**; see
  [the data notice](src/emblem32/data/README.md).
- The subject finder is [U²-Net](https://github.com/xuebinqin/U-2-Net) (its small
  version, Apache 2.0), downloaded from the rembg project and not included here.
- Faces are found and taken apart by three models of Google's MediaPipe (BlazeFace, Face Mesh
  and the multiclass selfie segmenter; Apache 2.0 by their model cards), downloaded from Google
  and not included here. They run on [LiteRT](https://github.com/google-ai-edge/LiteRT)
  (Apache 2.0).
- Optional models for the torch engine, downloaded from their publishers and not included
  here: [DINOv2 small](https://huggingface.co/facebook/dinov2-small) and
  [SAM ViT-B](https://huggingface.co/facebook/sam-vit-base), both Apache 2.0, and
  [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32), whose
  [code is MIT licensed](https://github.com/openai/CLIP) and whose model page states
  no licence for the weights.
- The painting in the example is in the public domain; the photograph of it is from the
  Mauritshuis, by way of [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:1665_Girl_with_a_Pearl_Earring.jpg).
- The paintings beside the cartoon style are [Countess Széchenyi](https://clevelandart.org/art/1988.57)
  and [Benjamin Rouse](https://clevelandart.org/art/1950.346), Cleveland Museum of Art, CC0.
- The older engines' face detector ships with OpenCV under its own BSD-style licence.

This is an unofficial fan project. It is not affiliated with, endorsed by or sponsored
by Activision, Treyarch or bo2emblem.online. Call of Duty and Black Ops are trademarks
of Activision Publishing, Inc. The tool does not touch the game or its files.

## Development

```bash
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run python examples/make_images.py            # redraw the example images
```
