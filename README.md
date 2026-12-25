# emblem32

Turns a photograph into an emblem for *Call of Duty: Black Ops II*, built from nothing but the editor's own
shapes, 32 at most, with a guide for placing each one by hand.

![Six photographs, the flat drawing made from each, and the emblem built from that](docs/images/best.webp)

*Top: the photograph. Middle: the flat drawing the tool makes of it, a few plain parts in a few colors.
Bottom: that drawing rebuilt from at most 32 of the game's shapes. Default settings, nothing marked by hand.
Picked from the better results. Five are from the benchmark; [here are all 35](benchmark/README.md#results),
good and bad.*

## The app

![The app: a photograph goes in, turns into a flat drawing, is built from shapes, and is placed layer by layer](docs/images/app.webp)

*The builds are shown faster than they are: one takes 30 to 45 seconds on a desktop CPU (Ryzen 7 7700X).*

Drop in a photo and half of it turns into the flat drawing, which follows every change you make. Build it, lay
it over the photo to compare, ring a part that came out wrong to have only that drawn again, or pick up any layer and move it.
Then the guide shows each move before you make it, on the computer or on a phone next to the television.

```bash
git clone https://github.com/tukare1009/emblem32
cd emblem32
uv sync
uv run emblem32 app
```

Needs Python 3.12 or later and [uv](https://docs.astral.sh/uv/). It runs on the CPU, offline: no picture
leaves your computer, except to a phone you let in. For photographs, press *fetch the finder* first: a
61 MB download, once, that finds the subject and the parts of a face, and reads writing.

![The guide on a phone, in the dark and the light theme](docs/images/app-phone.webp)

## Writing

Words and numbers in a picture are read, and set in the game's own letters and digits.

![Three signs, each with its emblem beside it](docs/images/letters.png)

## Faces

A face is found by itself and drawn part by part, in one of three styles: clean, cartoon, or art.

![Two paintings, each with its emblem in the clean style and in the cartoon style](docs/images/cartoon-style.png)

*The painting, the clean style, the cartoon style. These two came out well. Hats, wigs and
heads turned far to the side often do not.*

## What works

One subject, from the front or the side, with bold shapes and clear edges. Fur, crowds and small print do
not survive in 32 shapes. Your own drawings and logos work too, and are easier.

No emblem here has been placed in the game itself yet. The shapes follow bo2emblem.online's copy of the
editor.

## More

- [Using it](docs/usage.md): the command line, every option, faces, the older engines
- [How it works](docs/method.md), and [what was tried and dropped](docs/decisions.md)
- [How it was measured](benchmark/README.md), and [what is still wrong](docs/status.md)
- [How the app was designed](docs/ui.md)

## Credits

The shape outlines come from [bo2emblem.online](https://bo2emblem.online), an independent fan site.
**The MIT licence covers the code, not the shape data**; see [the data notice](src/emblem32/data/README.md).
The models, the pictures and their licences are listed in [docs/credits.md](docs/credits.md).

This is an unofficial fan project. It is not affiliated with, endorsed by or sponsored by Activision,
Treyarch or bo2emblem.online. Call of Duty and Black Ops are trademarks of Activision Publishing, Inc. The
tool does not touch the game or its files. Use pictures you have the right to use.
