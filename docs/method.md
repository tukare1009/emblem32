# Method

The input is a picture. The output is at most 32 layers, each a shape from a fixed set
with a position, width, height, turn, optional flip and color. This page follows the flat
engine, the default, and names the module that does each step. The older engines are
described [further down](#the-older-engines). [decisions.md](decisions.md) says why it is
built this way.

## 1. The sheet: decide what the drawing is

A *sheet* is the picture as a few flat parts in a few colors. It is the ceiling: what is
lost here cannot come back. A picture is taken for a drawing if a few colors cover most of
it and most of it is flat; otherwise it is a face if it shows a person's, a photograph, or a
scene if no subject is found. The kind can also be chosen by hand.

**A drawing** (`flat/sheet.py`). Dark lines are lifted off first. A line with one color on
both sides, such as a mouth or a whisker, is kept as drawing. A thin line between two
colors is taken out, since the colors already show that edge. The rest is split into parts
by a watershed, and neighbors are merged by the color step across the border they share.

**Writing** (`flat/text.py`) is dealt with before anything else. One network finds lines, another reads them,
and only a reading it is almost certain of counts: in the pictures the limit was set on, words reached 0.99
and more, windows and spokes that looked like letters 0.97 at most. The writing is then painted out, so the sheet is drawn as if it had never been
there, and the letters go on top at the end, evenly set in their own proportions. The search itself never uses
a letter: a stray E in a tiger would look like a mistake.

**A photograph** (`flat/subject.py`, `flat/photo.py`, `flat/mirror.py`). The subject is
found by a small network and its outline refined with GrabCut. If the subject is seen from
the front, it is straightened and its two halves are averaged, which removes one-sided
light. Texture is smoothed away while edges stay, contrast is raised at the size of a
feature, and k-means picks the tones. The ground becomes one color that keeps its hue and
moves in lightness until the subject's outline shows.

**A photograph by its parts** (`flat/parts.py`), if asked for. A network (MobileSAM) is asked about a grid
of points on the subject, and the masks it is sure of are kept once each. Every part gets its middle color,
a little stronger, or two if it clearly has two. Parts that touch are pushed apart in
lightness. A large part gets one plain shadow, what no part covers gets soft tones, the likeliest head
a light side, a round part with a dark middle an eye, and many long dark lines become a few bold ones. Alike
colors that never touch then become one.

**A face** (`flat/face.py`, `flat/portrait.py`, `flat/marks.py`). Small networks find the face,
478 points on it, and what is hair, skin, neck and clothes. Each of those is painted in one to
three tones. Then come the features, a little larger than life: brows, eyes, the shadow under
the nose, lips, the mouth or teeth, glasses. For each, every shape is tried on the spot, and the
one that covers it best is taken, the same for both of a pair. These layers are decided here;
the cover is built beneath them.

**A face in the cartoon style** (`flat/cartoon.py`). The same networks, but the light on the face is
not followed. The face is one mass with one plain shade down its darker side; hair keeps at most
three tones; a beard, a jacket, a shirt and a tie are whole things with an edge. Then every
feature gets one shape, somewhat larger than life: nose, glasses as two equal rims and a bridge,
eyes, brows, mouth or teeth, and curls as a row of discs. A beard, a mustache and glasses each need
two signs before they are drawn, since a shadow is dark too. The ground is the one of five plain
colors that is least like anything in front of it. Layers that are left over become small lights.

**A face in the art style** (`flat/poster.py`). Nothing is laid on such a face. Its skin is split
into four tones of light, hair and clothes into two each, and every tone gets a color of the
chosen poster. Eyes and mouth are first drawn a little larger, and light is evened out by a
part. Then the pen goes over what light alone would lose: the iris and the upper lid, the line
of the mouth or the teeth, glasses, and a mustache if there is one. Several drafts are made, with
more or less even light and rounder or sharper masses, and the best is kept.

**The budget** (`flat/budget.py`). Each part is given a rough price in shapes and a worth:
its color step, its size, and how strongly it stands out as a small mark. The part with the
least worth for its price is painted over until the rest fits. Parts marked by hand are
never given up.

**Things that repeat** (`flat/rows.py`), for the same pictures as the details below and before them.
Weighed one by one in the search, nine equal triangles become nine different scraps. So three
or more small parts of one color on one ground that match when laid on each other are found
first, in the plan and in the picture itself, where a plan may have melted them together. One
shape, size and turn is fitted to their average: a bar for small long things and a circle for
small compact ones, unless another shape is clearly better. Those nearly in line are put in line,
and steps that are nearly even are made even, as long as nothing moves by more than about a
tenth of a grid cell; a slope or an arc stays one. Each is a layer set aside before the search. A
group comes whole or not at all, and groups take at most three eighths of the layers, with the
details half.

**Small details** (`flat/dots.py`), for drawn art at a detail setting of 0.25 or more. Parts
under 0.07% of the picture are cleaned away as noise, and stars and the glint in an eye went
with them. So the source is searched once more for small solid discs that stand out from calm
surroundings and are not in the sheet. Each becomes one circle on top, and its layer is set
aside before the search. The most visible come first, at most eight and at most a quarter of
the layers. Like discs at one height come together or not at all, so a long row of them is
left out. Two that mirror each other are placed so exactly.

## 2. The cover: place the shapes

**Scoring** (`flat/outline.py`). Layers are opaque and take their color from the sheet. The
cost of an emblem is the weighted area that ends up in the wrong color, plus a charge for
visible edges where the sheet has none, plus a price for every layer. For a single shape
the change in cost is a sum along its outline, looked up in running totals over each row,
so it costs the same for a large shape as for a small one.

**Search** (`flat/search.py`, `flat/compose.py`). Many chains of simulated annealing run
side by side. A step moves, resizes, turns or swaps a shape, recolors it, or removes it and
builds a new one where the picture is wrong. After each round the weaker half starts over
from the stronger. The work is done on a small copy of the sheet and finished on a larger
one. Mirrored parts are one decision that costs two layers. The budget is counted in steps,
not seconds, so the same seed gives the same emblem.

**The judge** (`flat/poster.py`), for the art style only. Two emblems can be equally far from
the draft while one of them has lost the person. So between rounds the network that found the
face looks at the best emblem of every chain. How sure it is that this is a face, how far the
features have moved, and whether light and dark fall where they do in the photograph decide,
together with the cost, which chains go on.

**Settling** (`flat/compose.py`, `flat/build.py`). Places and sizes are rounded to a tenth
of a grid cell and turns to a degree, each checked again as it is rounded. Layers that
nobody can see are dropped.

**The last touch** (`flat/smooth.py`), in the clean style at full effort. The search scores
every shape by itself, so two shapes that meet a pixel apart cost it almost nothing, while
an eye sees the step at once. Here small moves on the same grid are scored on the finished
picture (for a face, before its features are laid on top): around every pixel on a border, how much of a small disc has that pixel's color. On
a clean edge that is half; at a nick or in a sliver it is much less. Corners the sheet has
itself are free. The search's own cost and the price of awkward angles still count.

**One part again.** In the app a part of a finished emblem can be ringed and drawn again. The goal is
then the sheet inside the ring and the emblem as it is outside it, with the ring counting five times
as much, and all chains start from the finished layers at a low heat. On the middle line of an even
subject, layers that mirror each other are held as pairs first, so both halves change together. Finishing touches such as the light in an eye, which the sheet does not
hold, are set aside and put back on top.

## 3. The guide

`flat/guide.py` turns the rounded layers into steps: which shape and where it is in the
list, or which earlier layer to copy; color, size, turn, flip; and where its center and
its edges lie on the grid.

## The older engines

`--engine cpu` and `--engine torch` were the first version of this project. They look for the
layers that differ least from a flattened copy of the picture, and the layers may be
translucent (25, 50, 75 or 100% opaque). The steps below describe them.

![Four pictures, and each one rebuilt by the CPU engine and by the torch engine](images/before-after.png)

*Top: the example images. Middle: the CPU engine. Bottom: the torch engine, the better of two
attempts.*

### 1. Flatten the image (`simplify.py`)

Thirty-two flat shapes cannot draw a gradient, so matching one wastes layers. The
image is cropped square and reduced to a few solid regions, and the search matches
that copy.

- Art that is already flat, meaning at least 65% of its pixels have almost no
  gradient, only has its palette reduced, to 16 colors.
- Anything else is redrawn as polygons: bilateral and mean-shift smoothing, a
  k-means palette of 14 colors, then each region's outline simplified with Douglas-Peucker and
  painted large to small.

`--colors` sets the number of colors for either case.

If DINOv2 is available, its attention map marks what matters. There, colors count
for more in the palette, small regions survive and outlines keep more points. The
image is redrawn with four seeds and the version closest to the original is kept.

### 2. Decide where to look (`focus.py`)

Every pixel gets a weight: 1 on flat areas, up to 4.5 on edges. Spots given with
`--focus` add a bump. If OpenCV finds a face, its eyes and mouth become spots, and
the image is cropped closer if the face is small in the frame.

### 3. Score a candidate (`layers.py`)

For a candidate with mask *a* over canvas *c*, the result is *c*(1 − *a*) + *a* ×
color. The weighted squared error against the target is quadratic in the color, so
the best color has a closed form. The search only explores shape, position, size,
angle, flip and opacity. The error has an extra term for luminance, because
subjects are recognized by light and dark more than by hue.

### 4. Build the stack

Layers are added from the bottom up in three phases: large shapes for the first 20%
of the layers, small ones up to 75%, then any size, with translucency allowed for
large shapes. Most candidates are placed where error remains.

**The CPU engine** (`cpu_search.py`) samples candidates at low resolution,
hill-climbs the best eight, climbs three of those again at full resolution and keeps
the winner.

**The torch engine** (`torch_search.py`) scores up to 150,000 random candidates per
layer in batches, keeps up to 768 of the best and mutates them for up to 64 rounds.
Feature layers get that full budget. Structure layers get a third of the candidates and
shading layers half, both with fewer rounds, unless `--thorough` is given. The engine
adds:

- *Fitted candidates.* Connected regions of remaining error are measured by their
  second moments, and shapes are tried at that position, size and angle.
- *A structure builder.* It first paints the target's largest regions, one layer
  each. Regions come from Segment Anything if available, otherwise from color.
- *Spot searches.* Each focus spot gets its own search. Otherwise a small eye always
  loses to a large seam somewhere else.
- *Underlays.* Layers only ever go on top, so a search cannot put a white under a
  pupil it has already placed. Small winners are also tried with a copy 1.35 times
  larger beneath them.
- *A few gradient steps* on each winner before it is placed.

Every winner is scored again with the reference rasterizer before it is accepted.

### 5. Differentiable rasterizer (`raster.py`)

Each shape is stored once as a signed-distance texture. Rendering a batch of
candidates is one `affine_grid` and one `grid_sample`. The edge is drawn after
sampling, with its width set in output pixels, so it is equally sharp at any size.

For gradients the edge is a sigmoid of the distance in screen pixels, computed from
the stored distance gradient and the shape's transform. The width can start at 2.5
pixels and shrink to 0.35. While it is wide, a shape a few pixels from an edge still
feels a pull toward it.

### 6. Polish the whole stack (`polish.py`, `cpu_search.py`)

1. Adam moves, scales, rotates and recolors all layers together. The loss is weighted
   color and luminance error, edge mismatch, two blurred copies of the color error
   and, if available, a DINOv2 feature distance.
2. Neighbors in the stack are swapped while that helps, and all colors are solved in
   one least squares problem.
3. Large layers that contribute almost nothing are dropped, their slots are filled by
   a new search, and the polish runs again.
4. A last hill-climb with the reference rasterizer may also change shapes.

The CPU engine goes straight to step 4, with four sweeps, and then solves the colors.

### 7. Choose between attempts (`pipeline.py`)

Results vary between seeds, so `--best-of N` builds several. With models, DINOv2 and
CLIP each rank the attempts by distance to the original image, and the best total
rank wins, so that the model with the wider spread does not decide alone. Ties go to
the lowest weighted sum, DINOv2 plus three times CLIP. With two attempts that means the
weighted sum decides whenever the two models disagree. Without models, the choice uses
pixel and edge error. Every attempt's render is kept, because
the scores are not always right about which one looks best.

## Prior work

The flat engine stands on [GrabCut](https://doi.org/10.1145/1015706.1015720),
[U²-Net](https://arxiv.org/abs/2005.09007), [rolling guidance
filtering](https://doi.org/10.1007/978-3-319-10578-9_53) and simulated annealing. Pricing
every layer, so that a shape has to earn its place, comes from minimum description length,
used [to segment pictures](https://people.csail.mit.edu/hmobahi/pubs/segmentation_ijcv2011.pdf)
by counting the cost of regions and their borders.

In the older engines, the greedy build follows the same idea as
[Primitive](https://github.com/fogleman/primitive). Optimizing vector shapes by
gradient through a soft rasterizer comes from
[diffvg](https://people.csail.mit.edu/tzumao/diffvg/) and layer-wise refinement from
[LIVE](https://arxiv.org/abs/2206.04655). The position noise during the polish is
inspired by [3D Gaussian Splatting as MCMC](https://arxiv.org/abs/2404.09591). This
project applies them to a fixed set of shapes and 32 layers.
