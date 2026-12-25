# Using emblem32

Nearly everything here is in the app as well, except the older engines.

```bash
uv run emblem32 picture.png -o runs/picture
```

`--effort quick` is a rougher look in a few seconds. The very first run also compiles the search,
which takes a minute or two, once. `uv run emblem32 --help` lists every option.

## What you get

| File | What it is |
|---|---|
| `guide.html` | The guide as one page: every layer with the shape, color, size, turn and place |
| `guide.txt` | The same steps as text |
| `emblem.png`, `emblem.svg` | The finished emblem |
| `sheet.png` | The flat drawing it was built from |
| `layers.json` | The layers as numbers |

The game shows a 10 by 10 grid and no numbers, so the guide gives lengths in grid cells from the
center lines. Every value in it is one the emblem was built from. The same seed gives the same emblem on
the same library versions.

## The guide on a phone

In the app, press *phone* and scan the code with a phone on the same Wi-Fi. That opens the app to your home
network until you close it again; until then it listens on this computer only. Pictures are kept in
`~/.emblem32` and go nowhere else, except to a phone you let in.

## When the result is not what you wanted

| Option | Use it when |
|---|---|
| `--seed 1`, `2`, ... | It is nearly right. Same settings, other shapes: a notch here may be gone there. Give each its own `-o` folder. In the app, press *build another version* and drag the line between the two |
| *redraw a part*, in the app only | One part came out wrong and the rest is good. Put the ring around all of that part. It is drawn after the flat drawing again, so it mends what the build got wrong, not what the flat drawing lacks, and a part that was already clean can come out worse. The rest stays nearly as it is: on six pictures, under one percent of what lies outside the ring changed. Changes made by hand inside the ring are drawn over. Not in the art style |
| `--focus X,Y` | A small thing was lost. What lies there is kept, whatever it costs. In percent; repeatable |
| `--detail 0` to `1` | It is too busy, or too bare |
| `--colors N`, `--layers N` | You want fewer |
| `--parts` | A photograph came out as patches and you want a head, a wing or a wheel instead. See [below](#by-its-light-or-by-its-parts) |
| `--subject L,T,R,B` | The wrong thing was cut out of a photograph |
| `--halves match` or `free` | The two halves should mirror each other, or should not. A face has its own rules, so this and `--detail` do nothing for one |
| `--kind face`, `photo`, `drawing` or `scene` | It took the picture for something else. In the app, press the right one next to the finished emblem |

## Photographs

Fetch the finder first, or most photographs come out badly. It is a few small models that find
the subject and the parts of a face, and read writing: a 61 MB download from the
[rembg](https://github.com/danielgatis/rembg) project, Google's
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and
[OpenCV's models](https://github.com/opencv/opencv_zoo) on Hugging Face, needed once.
After that everything runs offline, and no picture leaves the computer. In the app, press *fetch the finder*.

```bash
uv run emblem32 photo.jpg -o runs/photo --fetch-finder
```

### Writing

Once the finder is there, words and numbers in a picture are read and set in the editor's own letters and
digits, one layer for each. Only what is read for sure: words and numbers of at least two characters, and a single one in line with them, larger than about a
twentieth of the picture, in the Latin alphabet. Small letters become capitals, the only kind there is.
At most half the layers go to writing. Faces, matching halves and the cartoon and art styles go without. If a
pattern is taken for writing, press *writing* beside what was found in the app, or add `--no-letters`.

In the editor letters are in a tab of their own, not under Tools, and may have to be unlocked by playing first.

### By its light or by its parts

A photograph's subject is normally drawn by the light on it. It can also be drawn by its parts, such as a
head, a wing or a wheel, each in a color of its own. Neither is better for every picture: in
[a blind trial](decisions.md#drawing-a-photo-from-its-parts) on 60 photographs the parts won 32 and
the light 25. The parts tend to look more like the photograph, and can cut a head into pieces. So try both.

This needs one more install and one more download, 45 MB, once:

```bash
uv sync --extra parts
uv run emblem32 photo.jpg -o runs/photo-parts --parts --fetch-parts
```

In the app, *follow: light or parts* then shows beside a photograph, and the draft changes with it. It does nothing
for faces, drawings and scenes. With fewer than 32 layers the drawing is thinned out to fit.

## Faces

A person's face is found by itself and drawn part by part. There are two more styles
for faces. *Cartoon* draws whole, plain parts and larger features; it does best with a photograph
from the front, with the hair and the shoulders in it. *Art* is light and shadow in the colors of a
poster.

```bash
uv run emblem32 portrait.jpg -o runs/portrait --style cartoon
uv run emblem32 portrait.jpg -o runs/portrait --style art --palette ember
```

![Two paintings, their emblems in the clean style, and the art style in all four palettes](images/art-style.png)

*Vermeer's Girl with a Pearl Earring and Leonardo's Mona Lisa: the painting, the clean style, then the
art style as ember and orchid, and as harbor and moss.*

The palettes of the art style are `ember`, `harbor`, `orchid` and `moss`; in the app, a finished emblem changes
from one to another at a press. For the art style, crop close to the face. A mustache is
found by itself; `--mustache` and `--no-mustache` overrule that, since a thin or white one can be
missed. The art style takes a minute or two.

## The older engines

`--engine cpu` and `--engine torch` are the first version of this project. They lower the
pixel error against a flattened copy of the picture, with translucent layers, and write
`guide.png`, `template.txt` and `steps/`. They remain for comparison, and
[docs/method.md](method.md) describes them.

- The CPU engine takes about five minutes of processor time a picture, on one thread.
- The torch engine needs the PyTorch build for your hardware from
  [pytorch.org](https://pytorch.org/get-started/locally/), then
  `pip install "emblem32[models] @ git+https://github.com/tukare1009/emblem32"`. The
  `models` extra downloads about 1.1 GB from Hugging Face on first use; use the `torch`
  extra or `--no-models` to go without. It was run on an AMD Radeon RX 6950 XT with a
  ROCm build on Windows. NVIDIA cards should work but have not been tried.

## Working on it

```bash
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run python examples/make_images.py            # redraw the example images
```
