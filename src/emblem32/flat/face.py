"""Find a human face and name its parts.

Three small networks from Google's MediaPipe (Apache-2.0): one finds a face,
one puts 478 points on it, and one tells hair, skin and clothes apart. None knows who it is.
"""

import io
import math
import zipfile
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np

from .color import oklab
from .sheet import Arr
from .subject import NOT_IT, cache_dir, download, keep, model_path

# Points of the face mesh, in order around each part. "Left" is left in the picture.
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377] + [
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
]
EYES = (
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
)
IRISES = ([468, 469, 470, 471, 472], [473, 474, 475, 476, 477])  # the middle, then the rim
BROWS = (
    [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    [336, 296, 334, 293, 300, 276, 283, 282, 295, 285],
)
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291] + [
    375,
    321,
    405,
    314,
    17,
    84,
    181,
    91,
    146,
]
MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308] + [
    324,
    318,
    402,
    317,
    14,
    87,
    178,
    88,
    95,
]

GROUND, HAIR, BODY, SKIN, CLOTHES, OTHER = range(6)

_LEAST = 0.5  # least confidence that something is a face
_SMALLEST = 0.2  # least height of a face worth drawing part by part, in canvas widths

DETECTOR, MESH = "face_detector.tflite", "face_landmarks_detector.tflite"
PARTS = "selfie_multiclass_256x256.tflite"
_URL = "https://storage.googleapis.com/mediapipe-models/"
_POINTS = "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
_PARTS = "image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"
_SHA256 = {
    DETECTOR: "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    MESH: "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5",
    PARTS: "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
}


class Face(NamedTuple):
    points: Arr  # (478, 2) in canvas widths
    sure: float  # the network's own scale: about 10 to 25 for people, near 0 for no face
    turn: float  # -1..1: how far the head is turned; 0 is straight on


@cache
def _runner(model: Path) -> Any:
    from ai_edge_litert.interpreter import Interpreter

    out: Any = Interpreter(model_path=str(model), num_threads=4)  # type: ignore[no-untyped-call]
    out.allocate_tensors()
    return out


def _run(model: Path, image: Arr) -> list[Arr]:
    """Every output of a network for one float32 picture, the largest first."""
    net = _runner(model)
    net.set_tensor(net.get_input_details()[0]["index"], image[None].astype(np.float32))
    net.invoke()
    out = [net.get_tensor(d["index"])[0].copy() for d in net.get_output_details()]
    return sorted(out, key=lambda a: -a.size)


@cache
def _anchors() -> Arr:
    """Where the detector's 896 guesses are centered."""
    rows = []
    for cells, each in ((16, 2), (8, 6)):
        y, x = np.mgrid[:cells, :cells]
        spots = np.stack([(x + 0.5) / cells, (y + 0.5) / cells], -1).reshape(-1, 2)
        rows.append(np.repeat(spots, each, 0))
    return np.concatenate(rows)


def _detect(image: Arr, model: Path) -> list[tuple[float, Arr]]:
    """(score, six points: both eyes, nose, mouth, both ears) for every face, in 0..1."""
    small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    boxes, scores = _run(model, small / 127.5 - 1)
    score = 1 / (1 + np.exp(-np.clip(scores.reshape(-1), -50, 50)))
    raw = boxes.reshape(-1, 16) / 128
    points = raw[:, 4:].reshape(-1, 6, 2) + _anchors()[:, None]
    found: list[tuple[float, Arr]] = []
    for i in np.argsort(-score):
        if score[i] < _LEAST:
            break
        middle = points[i].mean(0)
        if all(np.hypot(*(middle - p.mean(0))) > 0.5 * np.ptp(p[:, 0]) for _, p in found):
            found.append((float(score[i]), points[i]))
    return found


def _mesh(image: Arr, eyes: Arr, middle: Arr, side: float, model: Path) -> tuple[float, Arr]:
    """(confidence, 478 points in 0..1) from an upright crop of `side` around `middle`."""
    size = image.shape[0]
    angle = math.atan2(eyes[1, 1] - eyes[0, 1], eyes[1, 0] - eyes[0, 0])
    c, s = math.cos(angle) * side / 256, math.sin(angle) * side / 256
    turn = np.array([[c, -s], [s, c]]) * size
    move = np.hstack([turn, (middle * size - turn @ [128, 128])[:, None]])
    crop = cv2.warpAffine(
        image,
        move,
        (256, 256),
        flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    points, *others = _run(model, crop / 255)
    sure = max(float(v.reshape(-1)[0]) for v in others)
    return sure, (points.reshape(478, 3)[:, :2] @ turn.T + move[:, 2]) / size


def is_human(face: Face, parts: Arr) -> bool:
    """Whether a face is a living person's. Animals, helmets and masks have faces as well.

    A person's is of skin, and comes with a neck, clothes or a fair amount of hair.
    """
    size = parts.shape[1]
    oval = np.zeros((size, size), np.uint8)
    cv2.fillPoly(oval, [np.round(face.points[OVAL] * size).astype(np.int32)], 1)
    tall = float(np.ptp(face.points[OVAL][:, 1]))
    within = parts[:, oval > 0].mean(1)
    if tall <= _SMALLEST or within[SKIN] < 0.6 or within[OTHER] > 0.1:
        return False
    share = np.bincount(parts.argmax(0).ravel(), minlength=len(parts)) / size**2
    return bool(share[BODY] + share[CLOTHES] > 0.005 or share[HAIR] > 0.15)


def can_run() -> bool:
    """Whether the networks can run here: there is no build of their engine for Intel Macs."""
    return find_spec("ai_edge_litert") is not None


def face_models() -> Path | None:
    """The folder with all three networks, if they are here and whole."""
    if not can_run():
        return None
    whole = all(model_path(sha, name) for name, sha in _SHA256.items())
    return cache_dir() if whole else None


def fetch_face_models() -> None:
    """Download the networks, check them, and keep them. Once is enough."""
    if not can_run() or face_models() is not None:
        return
    try:
        with zipfile.ZipFile(io.BytesIO(download(_URL + _POINTS))) as bundle:
            found = {name: bundle.read(name) for name in (DETECTOR, MESH)}
    except (zipfile.BadZipFile, KeyError) as error:
        raise ValueError(NOT_IT) from error
    for name, data in found.items():
        keep(data, name, _SHA256[name])
    keep(download(_URL + _PARTS), PARTS, _SHA256[PARTS])


def find_face(image: Arr, models: Path) -> Face | None:
    """The most prominent face in a square picture, if there is one."""
    best: Face | None = None
    # The detector wants the face at a middling size, so look again with a wide margin.
    for margin in (0.0, 0.25, 0.5):
        pad = int(margin * image.shape[0])
        wide = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        for _, spots in _detect(wide, models / DETECTOR)[:4]:
            spots = spots * (1 + 2 * margin) - margin
            eyes = spots[:2]
            middle = (spots[:2].mean(0) + spots[3]) / 2
            side = 3.2 * max(np.hypot(*(spots[1] - spots[0])), np.hypot(*(spots[3] - eyes.mean(0))))
            points = None
            for _ in range(2):  # the second look is centered on what the first one found
                sure, points = _mesh(image, eyes, middle, side, models / MESH)
                oval = points[OVAL]
                eyes = np.array([points[e].mean(0) for e in EYES])
                middle = (oval.max(0) + oval.min(0)) / 2
                side = 1.5 * float(np.ptp(oval, 0).max())
            assert points is not None
            if best is None or sure * side > best.sure * np.ptp(best.points[OVAL], 0).max() * 1.5:
                left, right, tip = points[234, 0], points[454, 0], points[4, 0]
                turn = float(np.clip(2 * (tip - left) / max(right - left, 1e-6) - 1, -1, 1))
                best = Face(points, sure, turn)
    return best if best is not None and best.sure > _LEAST else None


def look_again(image: Arr, face: Face, models: Path) -> tuple[float, Arr]:
    """(confidence, points) of a face in another picture, where it should still be."""
    oval = face.points[OVAL]
    eyes = np.array([face.points[e].mean(0) for e in EYES])
    side = 1.5 * float(np.ptp(oval, 0).max())
    return _mesh(image, eyes, (oval.max(0) + oval.min(0)) / 2, side, models / MESH)


def name_parts(image: Arr, model: Path) -> Arr:
    """(6, height, width): how likely each pixel is ground, hair, body, face, clothes, other."""
    small = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    score = _run(model, small / 255)[0]
    score = np.exp(score - score.max(-1, keepdims=True))
    share = (score / score.sum(-1, keepdims=True)).astype(np.float32)
    size = image.shape[1::-1]
    return np.stack(
        [cv2.resize(share[..., k], size, interpolation=cv2.INTER_CUBIC) for k in range(6)]
    )


def _filled(points: Arr, size: int) -> Arr:
    out = np.zeros((size, size), np.uint8)
    cv2.fillPoly(out, [np.round(points * size).astype(np.int32)], (1,))
    return out > 0


def has_mustache(image: Arr, face: Face, models: Path) -> bool:
    """Whether the upper lip has hair on it.

    Shadow alone looks much the same, so three signs are weighed: what the network calls hair,
    how much darker the lip is than the cheeks, and how much rougher. The weights were fitted
    on 32 portraits and then tried on 37 others: 34 right, and no mustache seen where none was.
    """
    size = 512
    points = face.points * image.shape[0]
    oval = points[OVAL]
    left, right = (points[e].mean(0) for e in EYES)
    # An upright close look, the same for every picture.
    middle = (oval.max(0) + oval.min(0)) / 2
    lean = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))
    scale = size / (1.5 * float(np.ptp(oval[:, 1])))
    turn = cv2.getRotationMatrix2D((float(middle[0]), float(middle[1])), lean, scale)
    turn[:, 2] += size / 2 - middle
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    close = cv2.warpAffine(image, turn, (size, size), flags=how, borderMode=cv2.BORDER_REPLICATE)
    points = (points @ turn[:, :2].T + turn[:, 2]) / size

    below = np.array([0, 0.012 * float(np.ptp(points[OVAL][:, 1]))])
    lip = np.vstack([points[[98, 2, 327]] + below, points[[291, 270, 0, 40, 61]]])
    upper = _filled(lip, size) & ~_filled(points[LIPS], size)
    cheeks = _filled(points[[205, 50, 101, 36]], size) | _filled(points[[425, 280, 330, 266]], size)
    if not upper.any() or not cheeks.any():
        return False
    light = oklab(close)[..., 0].astype(np.float32)
    smooth = cv2.GaussianBlur(light, (0, 0), 4)
    rough = light - smooth
    hair = max(float(name_parts(close, models / PARTS)[HAIR][upper].mean()), 0.01)
    darker = float(smooth[cheeks].mean() - smooth[upper].mean())
    rougher = float(rough[upper].std() / (rough[cheeks].std() + 0.004))
    sign = 3.04 * math.log10(hair) + 14.1 * darker + 0.75 * math.log(max(rougher, 0.01)) + 1.57
    return sign > 0


__all__ = [
    "Face",
    "can_run",
    "face_models",
    "fetch_face_models",
    "find_face",
    "has_mustache",
    "is_human",
    "look_again",
    "name_parts",
]
