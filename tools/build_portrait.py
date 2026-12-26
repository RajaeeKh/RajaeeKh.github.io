"""Build the homepage portrait assets from a photo and its World Tracing output.

    conda run -n research python tools/build_portrait.py img3d/IMG_5878

Reads   <run>.HEIC and <run>/ply/seed42_layer0.ply (one point per pixel, row by row)
Writes  img/portrait/photo.webp    the photo, also used as the point colours
        img/portrait/depth.webp    red and green: high and low bits of inverse depth, 0 = no point
                                   blue: how far the pixel is from an object in front of it
        img/portrait/camera.json   what js/portrait3d.js needs to turn depth back into points
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

OUT = Path(__file__).resolve().parent.parent / "img" / "portrait"
PHOTO_WIDTH = 720
PHOTO_QUALITY = 80
LEVELS = 1023          # 10-bit depth; level 0 is reserved for "no point"
EDGE_RATIO = 1.5       # neighbours this far apart in depth form an object edge
EDGE_MARGIN = 1.12     # points further than this from both sides of an edge float in mid-air
FRAY = 28              # width of the soft rim around gaps, in pixels


def load_photo(heic):
    """The photo upright and in sRGB, without any of the camera's metadata."""
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "photo.png"
        srgb = "/System/Library/ColorSync/Profiles/sRGB Profile.icc"
        subprocess.run(["sips", "-s", "format", "png", "--matchTo", srgb, heic, "--out", png],
                       check=True, stdout=subprocess.DEVNULL)
        pixels = np.asarray(ImageOps.exif_transpose(Image.open(png)).convert("RGB"))
    return Image.fromarray(pixels)


def load_points(ply, aspect):
    """Layer 0 as a (rows, cols, xyz) grid."""
    data = ply.read_bytes()
    start = data.index(b"end_header\n") + len(b"end_header\n")
    points = np.frombuffer(data, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)], offset=start)["xyz"]
    cols = round((len(points) * aspect) ** 0.5)
    return points.reshape(round(cols / aspect), cols, 3)   # fails if the photo and points differ in shape


def fit_camera(points):
    """Focal length and centre, in grid pixels, that best project the points onto their own pixels."""
    rows, cols = points.shape[:2]
    v, u = np.mgrid[:rows, :cols]
    x, y, z = np.moveaxis(points, -1, 0)
    fx, cx = np.polyfit((x / z).ravel(), u.ravel(), 1)
    fy, cy = np.polyfit((y / z).ravel(), v.ravel(), 1)
    return [fx, fy], [cx, cy]


def floating(z):
    """Points stretched between a near object and what lies behind it."""
    near, far = ndimage.minimum_filter(z, 5), ndimage.maximum_filter(z, 5)
    return (far > EDGE_RATIO * near) & (z > EDGE_MARGIN * near) & (z * EDGE_MARGIN < far)


def distance_from_front(z):
    """0 right beside an object in front, rising to 255 at FRAY pixels away from it."""
    distance = np.full(z.shape, 255, np.uint8)
    for r in range(FRAY, 0, -4):
        behind = z > EDGE_RATIO * ndimage.minimum_filter(z, 2 * r + 1)
        distance[behind] = round(255 * (r - 4) / FRAY)
    return distance


def main(run):
    photo = load_photo(run.with_suffix(".HEIC"))
    points = load_points(run / "ply" / "seed42_layer0.ply", photo.width / photo.height)
    z = points[..., 2]

    focal, center = fit_camera(points)
    inverse = 1 / z
    low, high = inverse.min(), inverse.max()
    level = 1 + np.rint((inverse - low) / (high - low) * (LEVELS - 1)).astype(np.uint16)
    level[floating(z)] = 0

    OUT.mkdir(parents=True, exist_ok=True)
    size = (PHOTO_WIDTH, round(PHOTO_WIDTH * photo.height / photo.width))
    photo.resize(size, Image.LANCZOS).save(OUT / "photo.webp", quality=PHOTO_QUALITY, method=6)
    packed = np.stack([level >> 8, level & 255, distance_from_front(z)], -1).astype(np.uint8)
    Image.fromarray(packed).save(OUT / "depth.webp", lossless=True, quality=100, method=6)
    camera = {
        "focal": [round(float(f), 2) for f in focal],
        "center": [round(float(c), 2) for c in center],
        "inverseDepth": [round(float(low), 5), round(float(high), 5)],
        "levels": LEVELS,
    }
    (OUT / "camera.json").write_text(json.dumps(camera) + "\n")
    print(f"{z.shape[1]}x{z.shape[0]} points, {np.count_nonzero(level == 0)} floating ones removed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
