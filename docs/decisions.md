# Decisions

What was decided, why, and what was tried and dropped. Newest thinking wins; an entry is edited when it turns out wrong.

## What is being made

**A flat, deliberate drawing, not the closest pixels.** The first engine lowers the pixel error, and more search made its pictures busier, not better: 32 shapes spent on shading leave none for the eyes. The new engine first decides what the drawing is (the *sheet*: a few flat parts in a few colors) and then covers that sheet with shapes. It is a separate engine, and the old ones stay available with `--engine cpu` and `--engine torch`.

**All layers opaque, colors fixed before the search.** Translucent layers make mud and are hard to copy by hand. It also makes scoring simple: what a shape changes can be summed along its outline instead of over its area, which is what makes thousands of tries a millisecond possible on a CPU.

**A layer has a price.** With cheap layers the fit is tighter and the picture looks worse, because outlines get patched with small shapes. An edge that runs across the drawing's own edges also costs extra. That removed ragged joins.

**Layers left over stay unused, for now.** A pear needs 12. Filling the rest with a gradient, nested steps of tone under one light, was built and judged blind against the plain emblems by a language model, and the plain ones were preferred 23 to 1. It was taken out again. A better use for them is still wanted.

Three more were tried and left out, in trials that are not stored here. A lower price for a layer at the end of the search copied the ragged edge of the sheet and once merged a skull's teeth. More detail in the sheet changed nothing for 16 of 26 pictures. Drawing the sky and ground behind a subject was preferred for use but looked worse drawn, and after a simpler version only 3 of 41 new photographs had a background it could draw.

**Things that repeat are one decision, not many.** The search weighs each part by itself and has no reason to draw nine feather marks alike, and a person sees at once when they differ. Larger parts, above 0.7 % of the canvas, are left to the search: a strawberry fitted that way lost its shape.

**Small details in drawn art get their layers first.** They are found in the sheet, before the search, so an emblem that would use all 32 layers has room for the glints in both eyes. Only discs, because a circle draws them exactly and noise is rarely round.

**The test of the objective.** Ten times the search must not look worse. It did under the old objective. It does not under this one.

## The sheet

**Parts are merged by the color step across their shared border**, not by their average colors, so a sky or a shaded ball stays one part.

**Drawings and photographs take different paths.** Photographs failed at the sheet, not at the covering. In order of effect, what helped:

1. Find the subject first and treat its ground separately. The finder is u2netp, a 4.6 MB model run through OpenCV, with GrabCut along the outline. Without it GrabCut works alone, and loses much of a subject that is close to its ground in color.
2. Cut the sheet down to a number of parts that the layers can carry, giving up what matters least first.
3. Raise contrast at the size of a feature.
4. For a subject seen from the front, average the two halves before choosing tones. It removes one-sided light. A lopsided subject is left alone, and the choice can be made by hand (`--halves`).
5. Keep the ground's hue and move its lightness until the outline shows.

**Small parts that hang on by a narrow neck go with the subject** if their color is nowhere in the ground: a pear's stem and leaf, which the network misses. What runs along the outline is left out, or fur gets a fringe. A blind judge had preferred the old engine's pear for exactly this; it was the one picture of 26.

**Large parts count for more when parts are dropped.** With every part weighed by detail alone, a wolf lost its white cheeks and kept specks.

**The borders of large parts are rounded off** away from features, because a photograph's borders are ragged and shapes cannot follow them.

**Tones closer than 0.085 become one**, or 0.05 when a simple subject gets five or more. (Distance in OKLab, chroma raised by 15%.) They cannot be told apart at a glance and cost layers. It cleaned up a mask with a pale, evenly lit face.

**Eyes get a tone of their own only when they would drown**: the darkest tone is a broad patch, and is clearly lighter than the darkest part of the eyes. Added to every face, the extra tone pushed out others and made a wolf worse.

**The eye finder keeps two pairs, not one**, because horns and brows can look like eyes. It knows nothing about eyes, only about pairs of small marks at about half the height of an even subject. It still misses on some masks, which is what marking by hand is for.

**A line counts as drawing when it has one color on both sides**, however thick it is: a mouth, a whisker, teeth. A line between two colors only repeats an edge the colors already show, so only thin ones are taken out. Treating every thick line as a line lost an outlined mask its outline.

**What was marked by hand is never given up**, neither cleaned away as a speck, nor dropped to save a layer, nor swallowed by a neighbor of its own color. In a photograph it gets a tone of its own if no other comes near. A face is the exception: there a mark only makes its place count more. The limit is a thing about 1.5 percent of the width across; below that nothing would show at the size the game draws an emblem. Before this a mark only raised a part's weight, and the pale whites of a small pair of eyes still lost to dark lines nearby.

Tried and dropped: a tone of its own for eyes found automatically, as marked spots get (one of four faces gained contrast, one lost its studs, two barely changed); letting small parts share the weight of a strong mark next to them (no help on drawings, worse on two of ten photographs); a larger budget for drawings (no feature came back, and one got busier); always putting back a small dark mark near the eyes after parts were cut (no difference on any of eight faces); holding the eyes the finder picks in drawings (on six of seven even drawings they were kept anyway, and on the wizard, which loses them, it picks the ends of the moustache); merging tones before the parts are laid out (it merged the wrong ones, since their colors change afterwards).

## Kinds of picture

**A picture is drawn by what it shows**: a face, a subject cut from a photograph, a drawing, or a scene used whole. Each kind has its own way to a sheet; everything after the sheet is shared. Auto-detection picks one, the app says which, and one press builds it as another.

**A face is drawn part by part**, not simplified from its colors. In a photograph eyes and a mouth are a few pixels among wrinkles and shadows, and simplifying tones either loses them or keeps the wrinkles as well. Networks say where the parts are: hair, skin, clothes, eyes, brows, lips.

**The features are placed first, on top, and stay.** Each gets the single shape that covers it best, and both of a pair get the same shape, so eyes match. The search then builds only what lies beneath and is free to do anything where a feature will cover it. Before this, the search spent layers on slivers around each eye, made two different eyes, and at times laid skin over one.

**Skin gets two tones**, and shadow keeps most of the skin's own hue. With three, faces broke into patches; with the photograph's own hues, shadows turned purple.

**With few layers the features go in this order**: pupils and mouth stay longest, then brows, whites, nose, lips, lids, glasses. They never take more than half.

**A mask is not a person.** The face network is as sure of a carved face as of a real one, so a person also needs skin where the face is, and a neck, clothes or a fair amount of hair. This was set on 12 photographs of 9 people and two Noh masks, a small sample. A bald head cropped tight is missed, and has to be chosen by hand.

A mustache is found by weighing three signs: hair as the network names it, darkness and roughness, each against the cheeks. Darkness alone could not tell it from a shadow. Fitted on 32 portraits, then tried once on 37 others: 34 right, no false alarm, three missed (two faint, one white). Labels were set by eye, two pictures left out as unclear. `--mustache` and `--no-mustache` overrule it.

## The cartoon style

**The light on a face is not drawn.** Following it cut faces into patches that read as a beard, a mask or two colors of skin. A cartoonist gives one side one shade and leaves it at that.

**Brows, eyes and hair are drawn as in the clean style; the rest is simplified.** A first version drew these too as plain bars, large eyes and one mass of hair. It was better drawn and less like the person: brows turned worried, gray and blond streaks were gone. Only a scowl is pushed a little further.

**Proportions are not exaggerated.** The idea was to stretch whatever is unusual in a face. But photographs of one person did not agree on what that was, beyond a few measures such as the size of the eyes, so it would have exaggerated the lens and the pose.

**No outline around the head.** It was tried. The search has to build it from pieces, and it broke into bits.

**One sign is not enough.** A shadow under the nose is as dark as a mustache, and hair over one eye looks like glasses to the network. So a beard has to be dark on chin and lip, or dark and rough; a mustache rough as well as dark; and glasses must be seen in front of both eyes.

**Lights fill the layers that are left over, and only on bare skin.** They are rounded like every other layer. This, hats, and pupils in small faces were put right after the trial below; none of its pictures had a hat or a face that small.

**It is offered beside the clean style, not in its place.** It passed a blind trial against that style on 24 official portrait photographs that no version had been set on: preferred on 23, better drawn on 21 (one undecided), more like the person on 16 (7 the other way, one undecided). Read this with care. It was the third trial of the style on photographs; the first two missed the mark that had been set, on 12 pictures each. The judge was a language model. All pictures were front views in studio light, and an earlier version did worse than the clean style on likeness in ten of twelve painted portraits. The photographs show real people and are not in this repository, so this trial cannot be repeated from it.

## The art style

**A second way to draw a face, next to the clean one.** Clean features look laid on. Here they are what light and shadow leave between them, as in a stencil or a cut-paper poster. For faces only so far.

**The colors are the poster's, not the picture's.** Four tones and a ground, ordered by lightness, so any set of five can be swapped for another without building again.

**What a person is known by is drawn on purpose.** Light alone lost the line of a closed mouth, glasses and mustaches.

**Glasses are the game's one ring, twice, on top.** Left to the search, frames were never whole. Two discs, one in the other, could be buried by later layers.

**A network that finds faces has a say in the search.** By cost alone, some of the best covers had lost an eye. It only knows that something is a face, not whose. On eight photographs of known people a separate face-recognition model, used only for checking, said how well the person survived; those pictures are not in this repository.

## Joins

**Nicks are judged on the finished picture.** In a small trial that is not stored here, the search's own cost agreed with blind verdicts on two good emblems of one picture about as often as a coin, and how much the outlines bend agreed far more often. So the last step works on that, for a few seconds.

**Tried and left out.** Charging more for slightly tilted edges changed little. Less detail by default helped some pictures and cost others a nose or a snout. Building eight emblems and letting a model of taste pick one was not clearly better in a blind trial, for eight times the work.

**More that was tried and left out.** These trials, like those in the next paragraph, are not stored here, and their verdicts came from a model, not from people. Charging for nicks and corners inside the main search, and making layers cheaper for the sake of outlines, came out no better than another seed. Layers left over as steps of light, smaller and lighter copies inside the large shapes, lost a blind trial on 16 unseen pictures: 3 to 13 on which is better drawn. They looked like windows and dents, and helped only where the picture itself had that light. Going back over small parts that came out wrong, with cheaper layers, came out even on 16 unseen drawings: 9 to 7 on drawn, 8 to 8 on use. It mended one part and broke the next.

**The person picks, not a score.** Two builds of one picture differ in small ways that matter, and nine simple scores of faults were tried as a way to choose. The best agreed with 11 of 16 blind verdicts on the set it was picked on and with 31 of 53 on three older sets, little more than a coin. So the app makes another version when asked and opens the comparison, one over the other with a line to drag.

**Close is not smooth, but looser is not better either.** On six tuning drawings, one oval slightly off the plan's edge looked smoother than the several shapes that followed it exactly. So a version of the search started from ovals found in the drawing, let round edges be off by a little for almost nothing, and could drop half of a mirrored pair. On 65 pictures frozen before any build, with the rule fixed before any sheet was seen, it was better drawn on 14 and worse on 19, with no clear side on 10; 22 came out identical. It is not in the tool. The skull and the balloon got rounder, but where an edge may be missed for free a thin ring falls apart, as on a racing car's wheels, and helmets got steps in their sides. The search's own cost had fallen on 16 of the 19 it lost. The verdicts came from a model; pictures and verdicts are not stored here.

**One part can be drawn again, and the person says which.** Mending parts by a score came out even, see above, because it could not tell a part it had mended from one it had broken. A person can. So the app draws only what is ringed, and shows the two versions one over the other. Holding mirrored layers as pairs mattered: without that, a skull's teeth and a mouse's mouth came back crooked. This was looked at on six pictures, not tried blind. It mended three parts that were wrong; on a coyote and a helmet that were already clean, it added small notches.

## Shapes and guide

**Every value is one a person can follow.** The game shows a 10 by 10 grid and no numbers, so places and sizes are given in tenths of a grid cell and turns in whole degrees, and the emblem is built from those rounded values. What the guide says is what the picture shows.

**Halves round up**, so two matching sides never read 2.5 and 2.6.

**The game's circle is not quite even.** Tests of symmetry therefore compare the layers, not the pixels.

## Fetching the finder

**If Python does not know a certificate, the system's curl is asked.** Windows adds a root certificate only when one of its own programs first needs it, so Python can refuse a site that is fine. Checking is never turned off, and the file must have the right SHA-256 either way.

## The app shows a draft

Before a build the app shows the flat drawing the engine would aim for, about a second after any change of the crop or the settings. A build takes up to two minutes, and most of what goes wrong is decided in that drawing: a wrong subject, a stray patch, a face not found. The engine does one thing at a time, in one thread, since its parallel parts must not be entered twice; so there is no draft during a build. For the art style it is the middle one of the nine drafts a build compares, so the result can differ a little.

## Letters only for writing

**The editor's letters and digits are used for writing that was read, and for nothing else.** They were left out at first, because the search would use an E or a 7 wherever its outline happens to fit. Reading first avoids that. It was tried on seven pictures with writing, six of them signs made for the purpose, and the words in all seven were read. In one, a tilted 7 standing apart from its word was too uncertain and was drawn from other shapes. Three more signs with outlined letters were read as well; the outline is dropped, since it would cost a second layer for each letter. In 141 pictures without readable writing nothing was read, at a limit that was set by looking at the same pictures; nor in 78 others tried afterwards. It can still happen, so the letters can be switched off.

The letters keep the game's proportions. Stretching each to the lettering in the picture made an I a block and let letters touch.

## Drawing a photo from its parts

**Finding parts first did not win, so it is a choice and not the default.** The flat drawing of a photo is made from patches of light, so a leg and a shadow are the same thing to it. A small network that finds parts (MobileSAM, Apache 2.0) can tell a head, a shell or a wing, and a drawing was made from those: each part keeps its own color, two if it clearly has two, and stripes become a few bold lines. It was tuned on 21 photos and looked better there.

It was then frozen and tried on 60 photos nobody had seen, of subjects that are not symmetric. Both sides used the same closer crop, and four fresh judges, a model and not people, saw each pair in both orders. As the cleaner cartoon emblem the new one won 32, today's won 25, and 3 had no clear side (two-sided sign test, p = 0.43). All 16 controls were right. The rule, written before any build, asked for p < 0.05.

On the second question, which one resembles the photo more, the new one won 34 to 15 (p = 0.009). That was a guard, not the question that decides, so it changes nothing here. The new way lost mostly where it cut a head into pieces.

Each way won on many pictures, and which one is easy to see in the draft before anything is built. So the app offers both for a photograph and starts with the light. The network runs on ONNX Runtime, an optional install, because PyTorch is far larger; 97 of 98 parts that mattered on the tuning photos came out the same in both. One fault was mended after the trial: a small eye lost its dark middle. Nothing else in the drawing changed at the usual settings.
