"""What a picture can show, and the ways to draw it with the flat engine."""

# A photo has one subject, which is cut out. A scene is a picture used whole.
KINDS = ("face", "photo", "drawing", "scene")

# Clean draws a thing part by part in its own colors. The others are for faces only so far:
# cartoon draws whole, plain parts and larger features, and art draws light and shadow in the
# colors of a poster.
STYLES = ("clean", "cartoon", "art")

# From the darkest tone to the lightest, then the ground.
PALETTES = {
    "ember": ("#1d1b38", "#8a2b46", "#e8703a", "#f7d9a0", "#2f8f8b"),
    "harbor": ("#14213d", "#2f5d7c", "#7fb3a6", "#f3e9d2", "#c8553d"),
    "orchid": ("#2b1a3d", "#7b2d6b", "#e0698a", "#fbe3c8", "#f2b134"),
    "moss": ("#1b2a26", "#3f5e4a", "#c9a24b", "#f4ecd0", "#8c3b2a"),
}
