# Method

The input is an image. The output is at most 32 layers, each a shape from a fixed
set with a position, width, height, rotation, optional flip, opacity (25, 50, 75 or
100%) and color. This page follows the pipeline in order and names the module that
does each step.

## 1. Flatten the image (`simplify.py`)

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

## 2. Decide where to look (`focus.py`)

Every pixel gets a weight: 1 on flat areas, up to 4.5 on edges. Spots given with
`--focus` add a bump. If OpenCV finds a face, its eyes and mouth become spots, and
the image is cropped closer if the face is small in the frame.

## 3. Score a candidate (`layers.py`)

For a candidate with mask *a* over canvas *c*, the result is *c*(1 − *a*) + *a* ×
color. The weighted squared error against the target is quadratic in the color, so
the best color has a closed form. The search only explores shape, position, size,
angle, flip and opacity. The error has an extra term for luminance, because
subjects are recognized by light and dark more than by hue.

## 4. Build the stack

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

## 5. Differentiable rasterizer (`raster.py`)

Each shape is stored once as a signed-distance texture. Rendering a batch of
candidates is one `affine_grid` and one `grid_sample`. The edge is drawn after
sampling, with its width set in output pixels, so it is equally sharp at any size.

For gradients the edge is a sigmoid of the distance in screen pixels, computed from
the stored distance gradient and the shape's transform. The width can start at 2.5
pixels and shrink to 0.35. While it is wide, a shape a few pixels from an edge still
feels a pull toward it.

## 6. Polish the whole stack (`polish.py`, `cpu_search.py`)

1. Adam moves, scales, rotates and recolors all layers together. The loss is weighted
   color and luminance error, edge mismatch, two blurred copies of the color error
   and, if available, a DINOv2 feature distance.
2. Neighbors in the stack are swapped while that helps, and all colors are solved in
   one least squares problem.
3. Large layers that contribute almost nothing are dropped, their slots are filled by
   a new search, and the polish runs again.
4. A last hill-climb with the reference rasterizer may also change shapes.

The CPU engine goes straight to step 4, with four sweeps, and then solves the colors.

## 7. Choose between attempts (`pipeline.py`)

Results vary between seeds, so `--best-of N` builds several. With models, DINOv2 and
CLIP each rank the attempts by distance to the original image, and the best total
rank wins, so that the model with the wider spread does not decide alone. Ties go to
the lowest weighted sum, DINOv2 plus three times CLIP. With two attempts that means the
weighted sum decides whenever the two models disagree. Without models, the choice uses
pixel and edge error. Every attempt's render is kept, because
the scores are not always right about which one looks best.

## Prior work

The greedy build follows the same idea as
[Primitive](https://github.com/fogleman/primitive). Optimizing vector shapes by
gradient through a soft rasterizer comes from
[diffvg](https://people.csail.mit.edu/tzumao/diffvg/) and layer-wise refinement from
[LIVE](https://arxiv.org/abs/2206.04655). The position noise during the polish is
inspired by [3D Gaussian Splatting as MCMC](https://arxiv.org/abs/2404.09591). This
project applies them to a fixed set of shapes and 32 layers.
