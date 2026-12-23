# Benchmark

35 pictures, 512 px square: 14 drawn for this project, 12 photographs of museum objects, 5 of
animals and 2 of buildings, a painting and an engraving. All may be published. There are no
photographs of people and no characters or logos.

Nine are held out: they were not looked at while the method was being changed, and were
judged only at the end. That holds for the first two tables. The last touch came later. By then
the earlier verdicts on these nine were known, and they were among those looked at when choosing
what to work on; its settings were not tuned on them.

## Run it

Fetch the subject finder once, as the results below were made with it.

```bash
uv run emblem32 examples/images/fox.png -o runs/fox --fetch-finder
uv run python benchmark/run.py runs/flat                         # the default engine
uv run python benchmark/run.py runs/cpu -- --engine cpu          # an older one, five minutes each
uv run python benchmark/sheet.py sheet.png runs/cpu runs/flat    # side by side
```

## Judging

A measure of closeness to the picture is the wrong judge here, because the older engines are
closer and look worse. So runs are compared blind, two at a time:

```bash
uv run python benchmark/judge.py pairs runs/pairs runs/key.json runs/cpu runs/flat
uv run python benchmark/judge.py score runs/key.json runs/verdicts.json
```

The judge sees the picture and two emblems, large and at 64 px, without names. Every pair
comes twice, in both orders, and a verdict that changes with the order counts as a tie. Among
them are pairs of the same emblem, which must tie, and emblems with slivers added, which must
lose. A picture is one vote, and a two-sided sign test says whether the difference could be
chance.

## Results

The flat engine against the CPU engine of v0.1.0, both with default settings and seed 0,
and with the subject finder fetched.
Top: the picture. Middle: v0.1.0. Bottom: the flat engine.

![Every benchmark picture with both emblems](before-after.webp)

| | Pictures | Looks more drawn | Preferred for use | Controls |
|---|---|---|---|---|
| Used while building it | 26 | 26 to 0 (p < 0.001) | 25 to 1 (p < 0.001) | 7 of 7 right |
| Held out | 9 | 8 to 1 (p = 0.04) | 7 to 1, 1 tie (p = 0.07) | 7 of 7 right |

The verdicts are in [judged/](judged), so the score can be worked out again:

```bash
uv run python benchmark/judge.py score benchmark/judged/held-out-key.json benchmark/judged/held-out-verdicts.json
```

And against the torch engine of v0.1.0, the better of the two on drawings, run on a graphics
card with seed 0 and without its optional models (`--engine torch --no-models`). The flat
engine had its subject finder.

| | Pictures | Looks more drawn | Preferred for use |
|---|---|---|---|
| Used while building it | 26 | 26 to 0 (p < 0.001) | 24 to 1, 1 tie (p < 0.001) |
| Held out | 9 | 8 to 0, 1 tie (p = 0.008) | 7 to 2 (p = 0.18) |

Both rows were judged together, with 7 of 7 controls right. `judge.py score` counts them as
one. The torch engine was preferred for the pear, the parrot and the rooster. On the fox, the
skull and the lighthouse drawing the judge saw a clear difference at full size and little at
64 px, and there the koi nearly matched too.

### The last touch (0.3.1)

The same engine with and without the step that joins shapes better, everything else equal.

| | Pictures | Looks more drawn | Preferred for use | Controls |
|---|---|---|---|---|
| Used while building it | 26 | 19 to 4, 3 ties (p = 0.003) | 14 to 6, 6 ties (p = 0.12) | 7 of 7 right |
| Held out | 9 | 6 to 3 (p = 0.51) | 5 to 2, 2 ties (p = 0.45) | 7 of 7 right |

The gain is small, less clear for use than for drawing, and nine pictures are too few to prove
it alone.
Everything else on this page, the picture and the times below included, was made before this
step. It adds about 5 s to a full build with 6 threads. The verdicts are in `joins-*`
and `joins-held-out-*`.

### Small details (0.3.2)

The same engine with and without the small round details, everything else equal. The pictures
are 17 drawings from Google's [Noto Emoji](https://github.com/googlefonts/noto-emoji) (v2.047,
most images under Apache 2.0) on a plain ground, `#2b4a5e`. Out of 54 picked by name, these are the ones the step
changes; the others come out the same.

| Pictures | Looks more drawn | Preferred for use | Controls |
|---|---|---|---|
| 17 | 13 to 4 (p = 0.049) | 12 to 5 (p = 0.14) | 7 of 7 right |

Two thirds on both questions had been set as the bar beforehand. The pictures were not used
while building the step. Of the drawings on this page the cat, the owl and the rocket change; they were used. Setting layers aside also sends the search another way, so part of the
difference, for better and worse, is not the details themselves. The tractor, the butterfly
and the nesting doll lost both questions. The verdicts are in `dots-*`; the pictures are not stored here.

### Things that repeat (0.3.3)

The same engine with and without the step that draws like things alike, everything else equal,
on 18 more Noto Emoji drawings prepared the same way. Out of 78 picked by name for things that
repeat, before looking at any, these are the ones the step changes. The code was fixed before they were built.
A review then found faults in it, such as long rows pushed off their places. Mending them changed four
of the 18, so a new judge saw the whole set again; the table is that second run, and the first had come out the same.

| Pictures | Looks more drawn | Preferred for use | Controls |
|---|---|---|---|
| 18 | 14 to 4 (p = 0.031) | 15 to 3 (p = 0.008) | 7 of 7 right |

The bar was again two thirds on both questions. The basket, the boar and the leopard lost both;
the abacus was preferred for use but looked less drawn. On this page the owl, the skull, the robot
and the castle change; they were used while building the step. The verdicts are in `rows-*`.

What to keep in mind:

- The judges were seven runs of a language model, not counting repeats, one for the second table and one for each row
  of the others, each new to the work. No person has judged these yet.
- They could not see which was which, but the two styles are easy to tell apart, and they
  recognized a picture when it came again the other way round. So the verdicts say which style
  is preferred as much as which emblem.
- After the first row was judged, the one picture the flat engine lost, the pear, led to a
  change that keeps a stem and a leaf. The sheet and the second table have the pear after it.
  That row was not judged again.
- The torch engine has not been compared with its optional models switched on.
- The CPU emblems were built from commit 6f2761a, shortly before v0.1.0. Four of them (cat, grey
  wolf, koi, pear) were rebuilt with v0.1.0 and came out identical.
- For some pictures at least one judge disliked both emblems: the tiger with its cub, the
  painted tiger, the elephant, the lion, the turtle, the rooster, the parrot and the owl jar.

| | Flat, full | Flat, quick | v0.1.0, CPU engine |
|---|---|---|---|
| Processor time a picture | about 150 s on 8 threads | about 10 s | 285 s on 1 thread |
| Wall time | 23 to 26 s | about 5 s | not measured on an idle computer |
| Peak memory | 300 to 480 MB | 180 to 410 MB | 155 MB |

Ryzen 7 7700X with other work running, three pictures for the flat engine and all 35 for the
older one (median). With half the cores busy a full build took about 43 s.

## The pictures

| Picture | Source | Licence | Held out |
|---|---|---|---|
| balloon | drawn for this project | MIT |  |
| brick-lighthouse | [Currituck lighthouse](https://commons.wikimedia.org/wiki/File:Currituck_lighthouse.jpg), Wikimedia Commons | Public domain | yes |
| buffalo-mask | [Buffalo Mask](https://www.clevelandart.org/art/1969.2), Cleveland Museum of Art | CC0 |  |
| castle | drawn for this project | MIT | yes |
| cat | drawn for this project | MIT |  |
| clay-horse | [Horse Head](https://www.clevelandart.org/art/1985.178), Cleveland Museum of Art | CC0 |  |
| fox | drawn for this project | MIT |  |
| gilt-rooster | [Rooster (Gallic Cock)](https://www.clevelandart.org/art/1972.227), Cleveland Museum of Art | CC0 | yes |
| golden-eagle | [Portrait of a golden eagle](https://commons.wikimedia.org/wiki/File:Portrait_of_a_golden_eagle.jpg), Wikimedia Commons | CC0 | yes |
| grey-wolf | [Grey Wolf Portrait](https://commons.wikimedia.org/wiki/File:Grey_Wolf_Portrait.jpg), Wikimedia Commons | Public domain |  |
| hippo | [Hippopotamus](https://www.clevelandart.org/art/1958.100), Cleveland Museum of Art | CC0 | yes |
| iron-helmet | [Savoyard Helmet (Todenkopf)](https://www.clevelandart.org/art/2013.50), Cleveland Museum of Art | CC0 |  |
| koi | drawn for this project | MIT | yes |
| lighthouse | drawn for this project | MIT |  |
| lion-statuette | [Statuette of a Lion](https://www.clevelandart.org/art/1920.2001), Cleveland Museum of Art | CC0 |  |
| marc-tiger | [Franz Marc - Tiger - G 13320 - Lenbachhaus](https://commons.wikimedia.org/wiki/File:Franz_Marc_-_Tiger_-_G_13320_-_Lenbachhaus.jpg), Wikimedia Commons | Public domain |  |
| noh-demon | [Noh Mask: Ko-beshimi](https://www.clevelandart.org/art/1972.70), Cleveland Museum of Art | CC0 |  |
| noh-mask | [Noh Mask](https://www.clevelandart.org/art/1955.557), Cleveland Museum of Art | CC0 |  |
| oni | drawn for this project | MIT |  |
| owl-jar | [Owl-shaped Jar](https://www.clevelandart.org/art/2020.178.1), Cleveland Museum of Art | CC0 | yes |
| owl | drawn for this project | MIT |  |
| parrot-engraving | [Parrot (PSF)](https://commons.wikimedia.org/wiki/File:Parrot_(PSF).png), Wikimedia Commons | Public domain | yes |
| pear | drawn for this project | MIT |  |
| ram-mask | [Ram Mask (Bolo)](https://www.clevelandart.org/art/2016.56), Cleveland Museum of Art | CC0 |  |
| robot | drawn for this project | MIT |  |
| rocket | drawn for this project | MIT |  |
| sea-turtle | [Green Sea Turtle (43781715354)](https://commons.wikimedia.org/wiki/File:Green_Sea_Turtle_(43781715354).jpg), Wikimedia Commons | Public domain |  |
| skull | drawn for this project | MIT |  |
| snow-wolf | [Wolf on snow (Unsplash)](https://commons.wikimedia.org/wiki/File:Wolf_on_snow_(Unsplash).jpg), Wikimedia Commons | CC0 |  |
| stone-elephant | [Elephant](https://www.clevelandart.org/art/1982.10), Cleveland Museum of Art | CC0 |  |
| teapot | [Teapot with Begonias](https://www.clevelandart.org/art/2022.168.a), Cleveland Museum of Art | CC0 |  |
| tiger-photo | [Panthera tigris altaica 13 - Buffalo Zoo](https://commons.wikimedia.org/wiki/File:Panthera_tigris_altaica_13_-_Buffalo_Zoo.jpg), Wikimedia Commons | Public domain |  |
| toadstool | drawn for this project | MIT | yes |
| windmill | [Upminster Windmill in 2021](https://commons.wikimedia.org/wiki/File:Upminster_Windmill_in_2021.jpg), Wikimedia Commons | CC0 |  |
| wizard | drawn for this project | MIT |  |

The museum photographs are from the Cleveland Museum of Art's Open Access collection. All
were cropped square and scaled.
