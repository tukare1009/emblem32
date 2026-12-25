# The app

A local web app: `emblem32 app`. Drop in a picture, watch the emblem being built, change it, then follow the guide on a phone next to the television.

## The one idea

The game never shows a number for a layer's position, size or angle. It shows a square with a 10 x 10 grid. So the app is a **measuring table**: the square is the largest thing on every screen, it always lies between rulers counted from the center lines, it wears the game's own grid when something is being placed, and whatever is being placed raises flags on the rulers where its edges meet the grid. Below it lies the **strip**: 32 places, one for each layer the game allows, each showing the real shape in its real color. The strip is the budget, the navigation, the build's progress and the checklist, all at once.

Nothing else in the app competes with that. Color belongs to the emblem. The frame is black, white and grey, and one yellow, which only ever means "the layer in your hand".

## What was studied, and what was taken

Principles only; no assets, text or code.

| Reference | Taken |
|---|---|
| The game's editor | Its grid, its words (layer, flip, free scale), its numbering from the bottom, red, green and blue as whole numbers |
| Teenage Engineering's printed and online guides | Explain a thing with a line drawing of the thing; lowercase labels; a few fixed controls, each with one job |
| LEGO and IKEA instructions | One action a step; the needed part shown alone; the finished picture always in view; large parts first |
| Assembly-instruction research (Heiser and Tversky; Agrawala) | Draw the change, not only the result; never skip a step |
| Nintendo's Game Builder Garage | Every step stands on its own; natural places to stop; progress is kept |
| Figma | Every number can be typed, stepped with the arrow keys, or dragged |
| Procreate | Controls at the thumb; everything else gets out of the picture's way |
| Affinity Designer | Compare two versions in place, with one edge dragged across |
| Linear | A quiet frame; alignment you feel rather than see |
| Printers' separation sheets | One plate per color, laid out in order: the strip |

Avoided on purpose: the usual look for this subject, red on black with a large headline and a mock editor.

## Rules

- **Type.** B612, drawn for aircraft displays, because the guide is read at arm's length in a dim room. Its Mono for every value. Sizes 12, 14, 16, 20, 24, 28, 44. Nothing under 12; in the guide, values are 24 or more.
- **Space.** 4, 8, 12, 16, 24, 32, 48. Square corners. Hairlines, never shadows.
- **Color.** Dark is true black for a dim room and an OLED phone; light is drafting-film grey, not white, so the emblem's own white still shows. Yellow is always a fill behind black, so it holds in both.
- **Labels** are lowercase nouns, buttons are verbs. No greetings, no exclamation marks, no icons where a word fits.
- **Live.** Anything that is changed shows its effect at once, before it is settled: the draft follows the crop, a poster shows while it is pointed at, the flags follow the layer in the hand. A change is kept when the button is let go, and can be undone.
- **Motion** shows where something went or what to do, never decorates. Screens change over in 160 ms. The engine's shapes glide to their new places, a finished emblem puts itself together once, from the bottom layer up, and the guide performs each move: from the middle, sized, turned, put in place. None of it happens when the system asks for less motion.
- **States.** Empty, working, failed and stopped are designed for every screen. An error says what failed and what to do.
- **Keyboard and touch.** Everything works with either, and nothing needs a drag. Single-letter keys can be switched off. Targets are at least 44 px on touch. Focus is always visible. `?` lists the keys.
- WCAG 2.2 AA. Color is never the only sign: done layers are struck through as well as dimmed.

Not allowed: gradients, glass, glows, emoji or sparkle icons, large rounded cards, hero sections, badges on everything, a component kit's look, marketing copy.

## Screens

1. **picture**: the square with the picture on one side of a handle and the draft on the other: what the engine would aim for with these settings, a second after they change. On the picture lie the lines of the face it found. A mustache is only spoken of where one was found; one that was missed is marked by tapping the upper lip. Drag and zoom to crop. Tap to mark what matters; drag a box if the subject was found wrongly. Beside it, the few choices that change the result. Writing that was read is spelled out beside it, and pressing it leaves the letters out. A photograph can follow the light or the parts, and the draft shows which is better. In the cartoon and art styles the choices that would do nothing are gone, and the posters show their colors.
2. **emblem**: the best so far while it builds, the strip filling. Then compare with the picture or another version, take a layer in the hand to move it, size it by its corners or turn it by its stalk, type its numbers, carry it along the strip to another place in the stack, change colors, swap the poster of an art emblem, hide or remove a layer. *Build another version* starts again from the picture with the same settings and another seed, without changes made by hand, and opens the comparison with the version it came from; *change the settings* goes back to the picture. *Redraw a part* puts a ring on the emblem, to press or drag into place; that part is drawn again and the comparison opens. *Try that part again* takes another try from the same version, not from the last try.
   A change that is not saved when you leave is saved as a new version, never lost.
3. **guide**: one layer at a time. Rulers flag its edges and a cross marks its center; the panel gives the plain shape and where to find it (press it to see the move again), color, size before turning, turn, center. *Done* moves on and is remembered, on every device; if the computer cannot be reached the page says so and tries again. On a phone the whole step fits between the browser's bars, 390 x 664, so nothing has to be scrolled with a controller in the other hand.

The theme control is one small half-filled circle at the end of the top line.

## Privacy

It listens on this computer only and keeps pictures in `~/.emblem32`. The only things it ever fetches from the internet are the subject, face and text finder and the part finder, each when its button is pressed. No picture leaves the computer, except to a phone that was let in.

Opening it to a phone is a separate, deliberate step: it then also listens on the home network, behind a key in the address, until that is closed again or the app stops. The connection is plain HTTP, so someone already able to read the traffic of that network could read the key. Open it at home, not on a public network.
