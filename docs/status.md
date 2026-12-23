# Status

What works, what does not yet, and what to do next. How it works is in [method.md](method.md),
why in [decisions.md](decisions.md), and how it is judged in
[the benchmark](../benchmark/README.md).

## Weak spots

- **Animals seen whole or from the side.** A lying lion, a tiger with a cub, an elephant and a
  turtle keep an outline and lose what is inside it. Faces from the front do far better.
- **Eyes.** Small eyes close under a brow or a hat brim are lost, as on the wizard. The finder
  only looks for a pair of small marks on an even subject. Marking them by hand works.
- **Paintings and engravings.** A picture without one clear subject turns into patches, and so
  does one drawn in fine lines.
- **Joins.** The last touch removes most small steps and nicks where shapes meet, not all of them.
  It can also trade one for another: in the benchmark the fox's nose became two ovals.
- **Things that repeat.** Up to twelve are drawn alike. Dense patterns, such as weave or a coat of
  spots, are only partly caught and can look like stray blocks: the basket, the boar and the leopard
  in the benchmark came out worse. A tractor's studs, which turn with the wheel, are not found.
- **Small details.** Only round ones are found, and only in drawn art. At most eight are drawn,
  fewer with fewer layers: a tractor's wheels got some of their studs, which reads as stray dots.
- **Rows of like things**, such as teeth or feather marks, do not always come out alike.

- **Faces in the art style.** A head turned to the side, or one half of a face in deep shadow, can
  lose an eye or the mouth. It takes a minute or two, longer than the clean style.

## Not known

- No emblem has been placed in the game itself. Shapes and transforms follow
  bo2emblem.online's copy of the editor.
- Blind verdicts so far come from a model, not from people.

## Next

1. A use for layers left over that makes the emblem better, not busier.
2. Place one emblem in the game by hand from its guide, and correct whatever is off.
3. Rows of like things as one decision, the way mirrored parts are now.
4. Find eyes that touch other lines.
5. Hold a shape in the middle of an even subject to the center line. It can end up a tenth of a
   cell beside it.
