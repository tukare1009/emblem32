# Benchmark

35 pictures, 512 px square: 14 drawn for this project, 12 photographs of museum objects, 5 of
animals and 2 of buildings, a painting and an engraving. All may be published. There are no photographs of people and no characters or logos.

Nine are held out: they were not looked at while the method was being changed, and were
judged once at the end.

## Run it

```bash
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

@RESULTS@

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
