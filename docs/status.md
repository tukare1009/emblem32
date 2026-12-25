# Status

What works, what does not yet, and what to do next. How it works is in [method.md](method.md),
why in [decisions.md](decisions.md), and how it is judged in
[the benchmark](../benchmark/README.md).

## Weak spots

- **Animals seen whole or from the side.** A lying lion, a tiger with a cub, an elephant and a
  turtle keep an outline and lose what is inside it. Faces from the front do far better.
- **Photos drawn by their parts** can cut a head into pieces, and two animals close together become a
  muddle. Drawing by the light is the default for that reason.
- **Writing.** A single character on its own, very small, curved or handwritten lettering, and other alphabets are not read. The
  letters look like the game's, not like the picture's.
- **Eyes.** Small eyes close under a brow or a hat brim are lost, as on the wizard. The finder
  only looks for a pair of small marks on an even subject. Marking them by hand works.
- **Paintings and engravings.** A picture without one clear subject turns into patches, and so
  does one drawn in fine lines.
- **Joins.** The last touch removes most small steps and nicks where shapes meet, not all of them.
  It can also trade one for another: in the benchmark the fox's nose became two ovals.
- **Things that repeat.** Up to twelve of 32 layers go to them, only in drawn art. Dense patterns, such as weave or a coat of
  spots, are only partly caught and can look like stray blocks: the basket, the boar and the leopard
  in the benchmark came out worse. A tractor's studs, which turn with the wheel, are not found.
- **Small details.** Only round ones are found, and only in drawn art. At most eight are drawn,
  fewer with fewer layers: a tractor's wheels got some of their studs, which reads as stray dots.
- **Faces in the cartoon style.** Made for photographs from the front in even light. Thin wire
  glasses come out heavy, a gray beard brownish, a small goatee is missed, a slight smile can
  turn into a smirk, and scraps can stay at a collar. In a trial on eight paintings a wide hat
  became a cap, a long pale wig was lost, and a head turned to the side lost its headscarf's shape.
- **Redrawing a part** can leave a nick of its own, and slivers can shift outside the ring. Another
  try may be cleaner. Two colors swapped by hand are swapped back inside the ring. It is not
  available in the art style.
- **Faces in the art style.** A head turned to the side, or one half of a face in deep shadow, can
  lose an eye or the mouth. It takes a minute or two, longer than the clean style.

## Not known

- No emblem has been placed in the game itself. Shapes and transforms follow
  bo2emblem.online's copy of the editor.
- Blind verdicts so far come from a model, not from people.

## Next

1. Round outlines without notches. The search is charged for every pixel it is off the flat drawing's
   edge, so it patches a curve with several shapes where one oval, slightly off, would look smoother.
   Starting from ovals and letting round edges be off for free lost a blind trial, because thin rings
   fell apart; see [decisions.md](decisions.md).
2. A larger blind test. Sixteen pictures, as in some trials so far, miss an improvement that is
   preferred six times in ten more often than they find it. About sixty would find one preferred seven
   times in ten; six in ten takes 160 or more.
3. Place one emblem in the game by hand from its guide, and correct whatever is off.
4. Find eyes that touch other lines.
5. Drawing photos by their parts more simply, then another blind trial on new pictures. By the engine's own
   estimate, 50 of 62 such drawings need more than 32 shapes, half of them over 53. The
   last one did not show it to be better than following the light; see [decisions.md](decisions.md).
