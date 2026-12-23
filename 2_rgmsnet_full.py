r"""
rGMS-Net: USABLE ROOFTOP AREA SEGMENTATION (Dhaka): THE WHOLE PROJECT, START TO END

A reading copy: each PART below is the exact, unchanged contents of the file named in its banner,
in the order the pipeline runs. The project itself is separate modules that import each other
(`from datasets import ...`, `from model import ...`), so RUN the original files in
C:\Rifat\geoAI\revision_2\ms_roofseg, not this one. PowerShell run scripts are included as comments.

How the final model (hA = RGB + height) was made
  1  Data              PART 1-5    AIRS mosaics, Dhaka images, external roof datasets, overlap groups, splits
  2  Height maps       PART 6      Depth Anything V2 Small -> relative height + slope per Dhaka image
  3  Data loading      PART 7      multi-scale crops, augmentation, ignore label 255
  4  Network           PART 8      MSRoofNet: dilated ResNet50, ASPP, U-Net decoder, deep supervision,
                                   HeightBranch through a zero-initialised 1x1 conv
  5  Loss / inference  PART 9      BCE + soft Dice, aux weights 0.2 / 0.4, sliding-window prediction
  6  Training          PART 10     Stage 1: roofs on AIRS + BONAI + WHU + Open Cities (runs/m1_msroofnet)
                                   Stage 2: Dhaka, frozen encoder, lr 1e-4, --height (runs/hA_*)
  7  Evaluation        PART 11-13  pooled IoU, bootstrap CI, RGB vs RGB+height, summary tables
  8  Commands          PART 14-15  run_multi.ps1 (Stage 1) and run_height.ps1 (hA: 5-fold CV + main split)
  9  Use               PART 16-18  predict new screenshots, height post-filter
 10  New labels        PART 19-22  model-assisted labelling with Label Studio

Not included (experiments and figures, not needed to reproduce hA): convert_rid.py and the RID stage,
compare_*.py except compare_height.py, make_*figure*.py, arch_assets*.py, learning_curve.py, the other run_*.ps1.

Practice lessons: interview_prep/lessons/B1-B4.
"""


# ==================================================================================================
# PART 1 / 22 · Prepare AIRS mosaics and the Dhaka images
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\prepare_data.py
# ==================================================================================================

"""Prepare data for the multi-scale rooftop model.

1. AIRS (Christchurch, 7.5 cm): the 1,671 Kaggle tiles (400x400) are pieces of
   3 larger scenes. Their filenames hold the pixel offset (tile_<x>_<y>), so we
   stitch them back into 3 mosaics. Training then cuts crops at random scales
   from the mosaics, which a 400 px tile cannot support (a 4x zoom-out needs a
   1,600 px window). Cells with no label tile are marked 255 = "ignore".
   A spatial hold-out (bottom 15 % of rows of each scene) is used for
   validation, so validation crops never overlap training crops.

2. Dhaka (237 labelled Google Earth images): we rebuild the exact split used in
   the submitted paper. The old Colab code sorted the files numerically, took
   test images by list POSITION (not by file number), seeded NumPy with 42 and
   shuffled the rest 80/20. Repeating those steps gives the same
   171 train / 43 val / 22 test images. We also write 5 CV folds over the
   215 non-test images.

Outputs go to ms_roofseg/data/.
"""
import glob
import json
import os
import re

import cv2
import numpy as np

AIRS_DIR = r"C:\Rifat\geoAI\revision_2\images_kraggle"
DHAKA_DIR = r"C:\Rifat\geoAI\revision_2\new anno-20261215T065105Z-1-001\new anno"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TILE = 400
IGNORE = 255
VAL_FRACTION = 0.15  # bottom part of each AIRS scene held out for validation


def stitch_airs():
    labels = glob.glob(os.path.join(AIRS_DIR, "label", "*_label.tif"))
    scenes = {}
    for p in labels:
        name = os.path.basename(p)[: -len("_label.tif")]
        scene, x, y = name.split("_")
        scenes.setdefault(scene, []).append((int(x), int(y), name))

    meta = {}
    for scene, tiles in sorted(scenes.items()):
        W = max(t[0] for t in tiles) + TILE
        H = max(t[1] for t in tiles) + TILE
        img = np.zeros((H, W, 3), np.uint8)
        lab = np.full((H, W), IGNORE, np.uint8)  # missing cells stay "ignore"
        for x, y, name in tiles:
            im = cv2.imread(os.path.join(AIRS_DIR, "images", name + ".tif"), cv2.IMREAD_COLOR)
            lb = cv2.imread(os.path.join(AIRS_DIR, "label", name + "_label.tif"), cv2.IMREAD_GRAYSCALE)
            img[y:y + TILE, x:x + TILE] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            lab[y:y + TILE, x:x + TILE] = (lb > 127).astype(np.uint8)
        np.save(os.path.join(OUT, f"airs_{scene}_img.npy"), img)
        np.save(os.path.join(OUT, f"airs_{scene}_lab.npy"), lab)
        # quick-look previews (downsampled 8x)
        cv2.imwrite(os.path.join(OUT, f"preview_airs_{scene}.jpg"),
                    cv2.cvtColor(img[::8, ::8], cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(OUT, f"preview_airs_{scene}_lab.png"), (lab[::8, ::8] == 1).astype(np.uint8) * 255)
        val_row = int(round(H * (1 - VAL_FRACTION) / TILE)) * TILE
        valid = lab != IGNORE
        meta[scene] = {
            "height": H, "width": W, "tiles": len(tiles),
            "gsd_m": 0.075, "val_row_start": val_row,
            "roof_fraction": float((lab[valid] == 1).mean()),
        }
        print(f"AIRS {scene}: {W}x{H}px, {len(tiles)} tiles, val rows >= {val_row}, "
              f"roof {meta[scene]['roof_fraction']:.3f}")
    return meta


def dhaka_split():
    num = lambda p: int(re.findall(r"\d+", os.path.basename(p))[-1])
    images = sorted(glob.glob(os.path.join(DHAKA_DIR, "images", "image*.png")), key=num)
    masks = sorted(glob.glob(os.path.join(DHAKA_DIR, "masks", "mask*.png")), key=num)
    assert [num(p) for p in images] == [num(p) for p in masks]
    names = [os.path.basename(p)[:-4] for p in images][:250]  # 237 files

    # --- exact replay of the Colab split (Phase 02 script, lines 84-127) ---
    np.random.seed(42)
    fixed_test_numbers = [14, 27, 25, 29, 30, 31, 32, 40, 66, 65, 72, 84, 104, 111,
                          116, 121, 118, 131, 136, 197, 184, 102]
    test_idx = [i - 1 for i in fixed_test_numbers]
    remaining = sorted(set(range(236)) - set(test_idx))
    np.random.shuffle(remaining)
    cut = int(0.8 * len(remaining))
    train_idx, val_idx = sorted(remaining[:cut]), sorted(remaining[cut:])

    split = {
        "note": "Replay of the submitted paper's split: test chosen by list position "
                "after numeric sort; image250 (position 237) was never used.",
        "train": [names[i] for i in train_idx],
        "val": [names[i] for i in val_idx],
        "test": [names[i] for i in test_idx],
        "unused": [names[i] for i in range(236, len(names))],
    }
    # 5-fold CV over every non-test image (the unused image joins the pool)
    pool = sorted(set(names) - set(split["test"]), key=lambda n: int(n[5:]))
    rng = np.random.RandomState(2026)
    perm = rng.permutation(len(pool))
    split["cv_folds"] = [[pool[j] for j in sorted(perm[k::5])] for k in range(5)]
    with open(os.path.join(OUT, "dhaka_split.json"), "w") as f:
        json.dump(split, f, indent=1)
    print(f"Dhaka: train {len(split['train'])}, val {len(split['val'])}, test {len(split['test'])}, "
          f"unused {split['unused']}, CV folds {[len(f) for f in split['cv_folds']]}")
    print("Paper test images (file names):", ", ".join(split["test"]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    meta = stitch_airs()
    with open(os.path.join(OUT, "airs_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    dhaka_split()


# ==================================================================================================
# PART 2 / 22 · Convert external roof datasets (BONAI, WHU, ...) for pretraining
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\convert_external.py
# ==================================================================================================

"""Convert external datasets into one common format for multi-context pretraining.

For every source we write data/ext/<source>/index.json with one entry per tile:
    {"img": path, "lab": path, "group": scene id, "split": "train" | "val" | "test"}
plus the source's nominal ground sampling distance (gsd_m) and context name.
Labels are uint8 PNGs: 0 = background, 1 = roof (or usable roof), 255 = ignore.
Validation tiles are held out by GROUP (whole source scene), so they never
overlap training tiles.

Sources handled here (Open Cities is converted by convert_opencities.py,
which needs rasterio):
  bonai      : 6 Chinese cities, Google Earth / Virtual Earth, off-nadir,
               roof polygons (not footprints); buildings flagged "ignore"
               become 255.
  whu_sat1   : 51 places worldwide, 0.3-2.5 m satellite, building masks.
  solarscope : Dhaka (Mohakhali) + Vijayawada drone tiles, 0.1 m, labels
               roof=1 / obstruction=2 -> usable = roof (1), obstruction = 0.
               Used ONLY as an external test set.
"""
import glob
import json
import os
import random

import cv2
import numpy as np

EXT = r"C:\Rifat\geoAI\revision_2\external"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ext")
VAL_FRACTION = 0.05
rng = random.Random(7)


def write_index(source, entries, gsd, context, note):
    d = os.path.join(OUT, source)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "index.json"), "w") as f:
        json.dump({"source": source, "gsd_m": gsd, "context": context, "note": note, "tiles": entries}, f, indent=0)
    n = {s: sum(e["split"] == s for e in entries) for s in ("train", "val", "test")}
    print(f"{source}: {len(entries)} tiles {n}, groups {len({e['group'] for e in entries})}")


def holdout(groups):
    g = sorted(set(groups))
    rng.shuffle(g)
    return set(g[:max(1, round(len(g) * VAL_FRACTION))])


def bonai():
    src = os.path.join(EXT, "bonai", "trainval")
    lab_dir = os.path.join(OUT, "bonai", "lab")
    os.makedirs(lab_dir, exist_ok=True)
    rows = []
    for jf in sorted(glob.glob(os.path.join(src, "labels", "*.json"))):
        with open(jf) as f:
            d = json.load(f)
        name = d["image"]["subimage_filename"]
        h, w = d["image"]["height"], d["image"]["width"]
        lab = np.zeros((h, w), np.uint8)
        ignore = []
        for a in d["annotations"]:
            poly = np.array(a["roof"], np.float32).reshape(-1, 2).round().astype(np.int32)
            if len(poly) < 3:
                continue
            if a.get("ignore", 0) > 0:
                ignore.append(poly)
            else:
                cv2.fillPoly(lab, [poly], 1)
        for poly in ignore:  # unclear buildings: excluded from the loss
            cv2.fillPoly(lab, [poly], 255)
        lp = os.path.join(lab_dir, name)
        cv2.imwrite(lp, lab)
        rows.append({"img": os.path.join(src, "images", name), "lab": lp,
                     "group": f"{d['image']['city']}/{d['image']['ori_filename']}", "city": d["image"]["city"]})
    val = holdout([r["group"] for r in rows])
    for r in rows:
        r["split"] = "val" if r["group"] in val else "train"
    write_index("bonai", rows, 0.45, "dense high-rise, East Asia (Google Earth, off-nadir)",
                "BONAI (Wang et al., TPAMI 2022); GSD 0.3-0.6 m, nominal 0.45")


def whu():
    src = os.path.join(EXT, "whu_sat1", "sat1")
    lab_dir = os.path.join(OUT, "whu_sat1", "lab")
    os.makedirs(lab_dir, exist_ok=True)
    rows = []
    for ip in sorted(glob.glob(os.path.join(src, "image", "*.tif"))):
        name = os.path.basename(ip)
        lab = (cv2.imread(os.path.join(src, "label", name), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        lp = os.path.join(lab_dir, name[:-4] + ".png")
        cv2.imwrite(lp, lab)
        img_png = os.path.join(lab_dir, "..", "img", name[:-4] + ".png")
        os.makedirs(os.path.dirname(img_png), exist_ok=True)
        cv2.imwrite(img_png, cv2.imread(ip, cv2.IMREAD_COLOR))
        rows.append({"img": os.path.normpath(img_png), "lab": lp, "group": name.split("_")[0]})
    val = holdout([r["group"] for r in rows])
    for r in rows:
        r["split"] = "val" if r["group"] in val else "train"
    write_index("whu_sat1", rows, 0.45, "mixed global cities (satellite)",
                "WHU Satellite dataset I (Ji et al., TGRS 2019); GSD 0.3-2.5 m, nominal 0.45")


def solarscope():
    root = glob.glob(os.path.join(EXT, "solarscope", "*", "training"))[0]
    lab_dir = os.path.join(OUT, "solarscope", "lab")
    os.makedirs(lab_dir, exist_ok=True)
    rows = []
    for lp0 in sorted(glob.glob(os.path.join(root, "labels", "*.png"))):
        name = os.path.basename(lp0)
        m = cv2.imread(lp0, cv2.IMREAD_UNCHANGED)
        lab = (m == 1).astype(np.uint8)  # usable = roof minus obstruction
        lp = os.path.join(lab_dir, name)
        cv2.imwrite(lp, lab)
        rows.append({"img": os.path.join(root, "tiles", name), "lab": lp,
                     "group": name.split("_")[0], "split": "test",
                     "city": "dhaka" if name.startswith("mohakhali") else "vijayawada"})
    write_index("solarscope", rows, 0.1, "South Asia: Dhaka (Mohakhali) and Vijayawada (drone)",
                "solarscope (github.com/Pai05/solarscope), labels MIT, imagery OpenAerialMap CC-BY 4.0; "
                "external test only")


if __name__ == "__main__":
    bonai()
    whu()
    solarscope()


# ==================================================================================================
# PART 3 / 22 · Convert Open Cities drone scenes
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\convert_opencities.py
# ==================================================================================================

"""Convert Open Cities AI Challenge drone scenes into 10 cm tiles + roof masks.

Run with an env that has rasterio + geopandas (geo_gpu):
    C:\\Rifat\\Anaconda\\envs\\geo_gpu\\python.exe convert_opencities.py

Per scene: the RGBA mosaic (about 5-7 cm) is resampled to 0.10 m and cut into
2048 x 2048 tiles. Building polygons are burned in as 1. Pixels outside the
image (alpha = 0) or farther than 30 m from any labelled building are 255
(ignore): the challenge labels do not cover every part of every scene, and an
unlabelled building must not be taught as "not roof". Drone mosaics are close
to nadir, so footprints are a fair stand-in for roofs.
"""
import glob
import json
import os
import random
from multiprocessing import Pool

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import from_bounds

SRC = r"C:\Rifat\geoAI\revision_2\external\opencities"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ext", "opencities")
GSD, TILE, MAX_TILES, BUFFER_M = 0.10, 2048, 120, 30.0


def convert_scene(tif):
    city, sid = os.path.basename(os.path.dirname(tif)), os.path.basename(tif)[:-4]
    rows = []
    with rasterio.open(tif) as src:
        g = gpd.read_file(tif[:-4] + ".geojson").to_crs(src.crs)
        g = g[g.geometry.notna() & ~g.geometry.is_empty]
        labelled_zone = g.geometry.buffer(BUFFER_M).union_all() if hasattr(g.geometry, "union_all") \
            else g.geometry.buffer(BUFFER_M).unary_union
        left, bottom, right, top = src.bounds
        step = TILE * GSD
        cells = [(x, y) for y in np.arange(top, bottom, -step) for x in np.arange(left, right, step)]
        random.Random(sid).shuffle(cells)
        os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
        os.makedirs(os.path.join(OUT, "lab"), exist_ok=True)
        for x0, y0 in cells:
            if len(rows) >= MAX_TILES:
                break
            tr = Affine(GSD, 0, x0, 0, -GSD, y0)
            win = from_bounds(x0, y0 - step, x0 + step, y0, src.transform)
            rgba = src.read([1, 2, 3, 4], window=win, out_shape=(4, TILE, TILE), boundless=True,
                            fill_value=0, resampling=Resampling.average)
            valid = rgba[3] > 0
            if valid.mean() < 0.5:
                continue
            zone = rasterize([(labelled_zone, 1)], out_shape=(TILE, TILE), transform=tr, fill=0, dtype="uint8")
            if (zone.astype(bool) & valid).mean() < 0.3:
                continue
            lab = rasterize(((geom, 1) for geom in g.geometry), out_shape=(TILE, TILE), transform=tr,
                            fill=0, dtype="uint8")
            lab[~valid | (zone == 0)] = 255
            name = f"{city}_{sid}_{int(x0)}_{int(y0)}.png"
            ip, lp = os.path.join(OUT, "img", name), os.path.join(OUT, "lab", name)
            Image.fromarray(np.moveaxis(rgba[:3], 0, -1)).save(ip)
            Image.fromarray(lab).save(lp)
            rows.append({"img": ip, "lab": lp, "group": f"{city}/{sid}", "city": city,
                         "roof_fraction": float((lab == 1).sum() / max(1, (lab != 255).sum()))})
    print(f"{city}/{sid}: {len(rows)} tiles", flush=True)
    return rows


if __name__ == "__main__":
    tifs = sorted(glob.glob(os.path.join(SRC, "*", "*.tif")))
    with Pool(6) as p:
        rows = [r for rs in p.map(convert_scene, tifs) for r in rs]
    # hold out whole scenes for validation: one per city where a city has >1 scene
    rng = random.Random(7)
    by_city = {}
    for r in rows:
        by_city.setdefault(r["city"], set()).add(r["group"])
    val = {rng.choice(sorted(gs)) for c, gs in by_city.items() if len(gs) > 1}
    for r in rows:
        r["split"] = "val" if r["group"] in val else "train"
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump({"source": "opencities", "gsd_m": GSD,
                   "context": "dense African cities (drone, near-nadir)",
                   "note": "Open Cities AI Challenge tier 1 (GFDRR), ODbL-1.0 / CC-BY 4.0; resampled to 0.10 m",
                   "tiles": rows}, f, indent=0)
    n = {s: sum(r["split"] == s for r in rows) for s in ("train", "val")}
    print(f"opencities: {len(rows)} tiles {n}, scenes {len({r['group'] for r in rows})}, val scenes {sorted(val)}")


# ==================================================================================================
# PART 4 / 22 · Find overlapping Dhaka screenshots
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\check_overlap.py
# ==================================================================================================

"""Find Dhaka images that show the same place (overlapping screenshots).

For every image pair: ORB keypoints -> ratio-test matches -> RANSAC homography.
A pair with many geometrically consistent matches shows the same ground.
We then estimate how much of each image the other covers, group overlapping
images into clusters, and report overlaps that cross the train/val/test split.
"""
import itertools
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from datasets import DATA, load_dhaka

MIN_INLIERS = 30


def feats(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(3000)
    k, d = orb.detectAndCompute(g, None)
    return np.float32([p.pt for p in k]), d, g.shape


def match(args):
    i, j, A, B = args
    (pa, da, sa), (pb, db, sb) = A, B
    if da is None or db is None or len(da) < 50 or len(db) < 50:
        return None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = [m for m, n in (x for x in bf.knnMatch(da, db, k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None
    src = pa[[m.queryIdx for m in good]]
    dst = pb[[m.trainIdx for m in good]]
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None or inl.sum() < MIN_INLIERS:
        return None
    # fraction of image B covered by image A (and the reverse)
    ha, wa = sa; hb, wb = sb
    ma = np.zeros((hb, wb), np.uint8)
    cv2.fillConvexPoly(ma, cv2.perspectiveTransform(
        np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]])[None], H)[0].astype(np.int32), 1)
    cov_b = float(ma.mean())
    try:
        Hi = np.linalg.inv(H)
        mb = np.zeros((ha, wa), np.uint8)
        cv2.fillConvexPoly(mb, cv2.perspectiveTransform(
            np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]])[None], Hi)[0].astype(np.int32), 1)
        cov_a = float(mb.mean())
    except np.linalg.LinAlgError:
        cov_a = 0.0
    return i, j, int(inl.sum()), round(cov_a, 3), round(cov_b, 3)


def main():
    with open(os.path.join(DATA, "dhaka_split.json")) as f:
        sp = json.load(f)
    names = sorted(sp["train"] + sp["val"] + sp["test"] + sp["unused"], key=lambda n: int(n[5:]))
    role = {n: r for r in ("train", "val", "test", "unused") for n in sp[r]}
    items = load_dhaka(names)
    F = [feats(img) for _, img, _ in items]
    jobs = [(i, j, F[i], F[j]) for i, j in itertools.combinations(range(len(items)), 2)]
    with Pool(10) as pool:
        res = [r for r in pool.imap_unordered(match, jobs, chunksize=64) if r]

    # union-find clusters of overlapping images
    parent = list(range(len(names)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, j, *_ in res:
        parent[find(i)] = find(j)
    clusters = {}
    for i in range(len(names)):
        clusters.setdefault(find(i), []).append(names[i])
    multi = sorted((c for c in clusters.values() if len(c) > 1), key=len, reverse=True)

    pairs = [{"a": names[i], "b": names[j], "inliers": n, "cover_a": ca, "cover_b": cb,
              "roles": f"{role[names[i]]}-{role[names[j]]}"} for i, j, n, ca, cb in res]
    cross = [p for p in pairs if "test" in p["roles"] and p["roles"] != "test-test"]
    cross_val = [p for p in pairs if "val" in p["roles"] and "train" in p["roles"]]
    with open(os.path.join(DATA, "dhaka_overlap.json"), "w") as f:
        json.dump({"pairs": pairs, "clusters": multi}, f, indent=1)

    print(f"{len(names)} images, {len(jobs)} pairs checked, {len(pairs)} overlapping pairs")
    print(f"images in an overlap cluster: {sum(len(c) for c in multi)} in {len(multi)} clusters; "
          f"largest cluster sizes: {[len(c) for c in multi[:10]]}")
    print(f"test images overlapping train/val/unused: {len(cross)} pairs, "
          f"{len({p['a'] if role[p['a']] == 'test' else p['b'] for p in cross})} of {len(sp['test'])} test images")
    print(f"val-train overlapping pairs: {len(cross_val)}")
    for p in sorted(cross, key=lambda p: -max(p["cover_a"], p["cover_b"]))[:15]:
        print("  ", p)


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 5 / 22 · Grouped train / validation / test split and 5-fold CV
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\make_grouped_split.py
# ==================================================================================================

"""Grouped, stratified Dhaka splits (all 237 images).

Overlapping screenshots (found by check_overlap.py) form a group, and a group
is never divided between train, validation and test. Groups are sorted by
usable-roof fraction and assigned in blocks, so each subset spans the same
range from mostly-obstructed to mostly-usable roofs.

  main : 80 / 10 / 10 split by group
  cv0..cv4 : 5-fold grouped cross-validation; for fold k the test set is
             fold k, about 10 % of the remaining groups is validation
             (early stopping only), the rest is training. Every image is
             tested exactly once across the 5 folds.
"""
import json
import os
import random

import numpy as np

from datasets import DATA, load_dhaka

SEED = 2026


def stratified_assign(groups, frac, n_bins, rng):
    """Sort groups by usable fraction, cut into blocks of n_bins, and give one
    member of each block to each bin (random order within the block)."""
    order = sorted(groups, key=lambda g: g["usable"])
    bins = [[] for _ in range(n_bins)]
    for b in range(0, len(order), n_bins):
        block = order[b:b + n_bins]
        slots = list(range(n_bins))
        rng.shuffle(slots)
        for g, s in zip(block, slots):
            bins[s].append(g)
    return bins


def main():
    with open(os.path.join(DATA, "dhaka_split.json")) as f:
        sp = json.load(f)
    with open(os.path.join(DATA, "dhaka_overlap.json")) as f:
        ov = json.load(f)
    names = sorted(sp["train"] + sp["val"] + sp["test"] + sp["unused"], key=lambda n: int(n[5:]))
    assert len(names) == 237
    usable = {n: float(lab.mean()) for n, _, lab in load_dhaka(names)}

    in_cluster = {n for c in ov["clusters"] for n in c}
    groups = [{"names": sorted(c, key=lambda n: int(n[5:]))} for c in ov["clusters"]]
    groups += [{"names": [n]} for n in names if n not in in_cluster]
    for g in groups:
        g["usable"] = float(np.mean([usable[n] for n in g["names"]]))
    rng = random.Random(SEED)

    flat = lambda gs: sorted([n for g in gs for n in g["names"]], key=lambda n: int(n[5:]))

    # ---- main 80/10/10: blocks of 10 groups -> 8 train, 1 val, 1 test
    bins = stratified_assign(groups, None, 10, rng)
    main = {"train": flat(sum(bins[2:], [])), "val": flat(bins[1]), "test": flat(bins[0])}

    # ---- 5-fold grouped CV
    folds = stratified_assign(groups, None, 5, rng)
    cv = []
    for k in range(5):
        rest = [g for j in range(5) if j != k for g in folds[j]]
        vb = stratified_assign(rest, None, 10, rng)
        cv.append({"train": flat(sum(vb[1:], [])), "val": flat(vb[0]), "test": flat(folds[k])})

    sp["main"] = main
    sp["grouped_cv"] = cv
    sp["groups"] = [g["names"] for g in groups if len(g["names"]) > 1]
    sp.pop("cv_folds", None)  # old folds ignored overlaps (image210/image250 leak); removed
    with open(os.path.join(DATA, "dhaka_split.json"), "w") as f:
        json.dump(sp, f, indent=1)

    def describe(s):
        u = lambda L: np.mean([usable[n] for n in L])
        return " | ".join(f"{k} {len(v)} (usable {u(v):.3f})" for k, v in s.items())
    print(f"{len(groups)} groups ({len(sp['groups'])} with >1 image)")
    print("main :", describe(main))
    for k, s in enumerate(cv):
        print(f"cv{k}  :", describe(s))
    # leakage check: no group member in two subsets
    for name, s in [("main", main)] + [(f"cv{k}", c) for k, c in enumerate(cv)]:
        where = {n: r for r, L in s.items() for n in L}
        assert len(where) == 237, name
        for g in sp["groups"]:
            assert len({where[n] for n in g}) == 1, (name, g)
    print("check passed: every image used once per split, no group split across subsets")


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 6 / 22 · Relative height + slope maps (Depth Anything V2 Small)
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\precompute_height.py
# ==================================================================================================

"""Relative height + slope maps for every Dhaka image, from Depth Anything V2 Small (Apache-2.0).

Saved as data/height/imageNN.npy, uint8 HxWx2 at native resolution:
  channel 0 = relative height (1st-99th percentile of the image mapped to 0-255; higher = closer to the camera)
  channel 1 = slope (gradient magnitude of the smoothed height, 99th percentile mapped to 255)
"""
import glob
import os
import re

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from datasets import DATA, DHAKA_DIR, load_dhaka
from depth_check import MODEL_ID, depth_map, slope_map


def main():
    out = os.path.join(DATA, "height")
    os.makedirs(out, exist_ok=True)
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(DHAKA_DIR, "images", "image*.png")))
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    net = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).cuda().eval()
    for i, n in enumerate(names):
        f = os.path.join(out, f"image{re.findall(r'[0-9]+', n)[-1]}.npy")
        if os.path.exists(f):
            continue
        _, img, _ = load_dhaka([n])[0]
        h = depth_map(proc, net, img)
        s = slope_map(h)
        np.save(f, np.stack([h, s], -1).__mul__(255).round().astype(np.uint8))
        if i % 50 == 0:
            print(i, n, img.shape, flush=True)
    print("done", len(names))


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 7 / 22 · Datasets: multi-scale crops and augmentation
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\datasets.py
# ==================================================================================================

"""Datasets with multi-scale cropping.

No image is ever squashed to a fixed square. Each training sample is a
crop x crop window taken after rescaling the image by a random factor s
(log-uniform in scale_range), so the network sees the same roofs at many sizes.

Label values: 0 = not usable / background, 1 = usable roof (Dhaka) or roof
(AIRS), 255 = ignore (padding, or cells with no label tile).
"""
import glob
import json
import math
import os
import random
import re

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
DHAKA_DIR = r"C:\Rifat\geoAI\revision_2\new anno-20261215T065105Z-1-001\new anno"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IGNORE = 255


# ---------------------------------------------------------------- helpers
def normalize(img):
    """uint8 RGB HxWx3 -> float32 3xHxW with ImageNet statistics (used everywhere).
    Extra channels (height, slope: uint8 0-255) are scaled to about -2..2 and appended."""
    x = img.astype(np.float32) / 255.0
    rgb = (x[..., :3] - MEAN) / STD
    if img.shape[-1] > 3:
        rgb = np.concatenate([rgb, (x[..., 3:] - 0.5) / 0.25], -1)
    return rgb.transpose(2, 0, 1)


def loguniform(a, b):
    return math.exp(random.uniform(math.log(a), math.log(b)))


def resize_img(img, w, h, interpolation):
    """cv2.resize for any channel count (OpenCV handles at most 4): RGB and extra channels separately."""
    if img.ndim == 3 and img.shape[-1] > 4:
        a = cv2.resize(np.ascontiguousarray(img[..., :3]), (w, h), interpolation=interpolation)
        b = cv2.resize(np.ascontiguousarray(img[..., 3:]), (w, h), interpolation=interpolation)
        return np.concatenate([a, b.reshape(h, w, -1)], -1)
    return cv2.resize(img, (w, h), interpolation=interpolation)


def resize_pair(img, lab, w, h):
    shrink = w < img.shape[1]
    img = resize_img(img, w, h, cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
    return img, lab


def geometric(img, lab):
    k = random.randint(0, 3)
    img, lab = np.rot90(img, k), np.rot90(lab, k)
    if random.random() < 0.5:
        img, lab = img[:, ::-1], lab[:, ::-1]
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


def photometric(img):
    """Mild colour changes and blur: Google Earth mosaics differ in season,
    haze and resampling sharpness."""
    x = img.astype(np.float32)
    if random.random() < 0.8:
        x = x * random.uniform(0.85, 1.15) + random.uniform(-20, 20)
    if random.random() < 0.5:
        g = x.mean(axis=2, keepdims=True)
        x = g + (x - g) * random.uniform(0.8, 1.2)
    if random.random() < 0.3:
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** random.uniform(0.8, 1.25)
    if random.random() < 0.2:
        x = x + np.random.normal(0, random.uniform(2, 6), x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.5, 1.2))
    return x


def appearance_strong(img):
    """Experiment A: roofs in odd colours, under shadow, stained, or blurred. RGB uint8 in and out."""
    x = img
    h, w = x.shape[:2]
    if random.random() < 0.5:  # hue rotation and saturation change: grey roof -> reddish / brown / bluish
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + random.randint(-25, 25)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.6, 1.5), 0, 255)
        x = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if random.random() < 0.4:  # synthetic shadow: a random quadrilateral darkened, soft edge
        m = np.zeros((h, w), np.float32)
        pts = np.array([[random.randint(-w // 4, w + w // 4), random.randint(-h // 4, h + h // 4)]
                        for _ in range(4)], np.int32)
        cv2.fillPoly(m, [cv2.convexHull(pts)], 1.0)
        m = cv2.GaussianBlur(m, (0, 0), random.uniform(2, 8))
        x = (x.astype(np.float32) * (1 - m[..., None] * random.uniform(0.3, 0.6))).clip(0, 255).astype(np.uint8)
    if random.random() < 0.3:  # stains: soft blobs darker or lighter
        m = np.zeros((h, w), np.float32)
        for _ in range(random.randint(1, 5)):
            cv2.ellipse(m, (random.randint(0, w - 1), random.randint(0, h - 1)),
                        (random.randint(5, w // 5), random.randint(5, h // 5)), random.uniform(0, 180), 0, 360,
                        random.uniform(0.5, 1.0), -1)
        m = cv2.GaussianBlur(m, (0, 0), random.uniform(3, 10))
        f = random.uniform(0.65, 1.3)
        x = (x.astype(np.float32) * (1 + m[..., None] * (f - 1))).clip(0, 255).astype(np.uint8)
    if random.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.8, 2.0))
    return np.ascontiguousarray(x)


def to_tensors(img, lab):
    return torch.from_numpy(normalize(img)), torch.from_numpy(np.ascontiguousarray(lab))


# ---------------------------------------------------------------- AIRS
class AIRSCrops(Dataset):
    """Random-scale crops from the stitched Christchurch scenes (7.5 cm).

    scale s=1.0 keeps 7.5 cm/px, s=0.25 gives 30 cm/px. Validation uses a
    fixed grid of crops at 3 scales from the held-out bottom band of each scene.
    """

    def __init__(self, split="train", crop=384, scale_range=(0.25, 1.0), length=2000,
                 val_scales=(0.35, 0.6, 1.0)):
        self.split, self.crop, self.scale_range, self.length = split, crop, scale_range, length
        with open(os.path.join(DATA, "airs_meta.json")) as f:
            self.meta = json.load(f)
        self.scenes = sorted(self.meta)
        self._arr = {}
        self.weights = [self.meta[s]["val_row_start"] * self.meta[s]["width"] for s in self.scenes]
        if split == "val":
            self.items = []
            for s in self.scenes:
                m = self.meta[s]
                y0, y1 = m["val_row_start"], m["height"]
                lab = self._arrays(s)[1]
                for sc in val_scales:
                    src = int(round(crop / sc))
                    if src > y1 - y0:
                        continue
                    for y in range(y0, y1 - src + 1, src):
                        for x in range(0, m["width"] - src + 1, src):
                            if (np.asarray(lab[y:y + src:8, x:x + src:8]) == IGNORE).mean() < 0.5:
                                self.items.append((s, x, y, src))
            self._arr = {}  # reopen lazily inside each worker

    def _arrays(self, scene):
        if scene not in self._arr:
            self._arr[scene] = (np.load(os.path.join(DATA, f"airs_{scene}_img.npy"), mmap_mode="r"),
                                np.load(os.path.join(DATA, f"airs_{scene}_lab.npy"), mmap_mode="r"))
        return self._arr[scene]

    def __len__(self):
        return self.length if self.split == "train" else len(self.items)

    def __getitem__(self, i):
        c = self.crop
        if self.split == "train":
            for _ in range(20):
                s = random.choices(self.scenes, weights=self.weights)[0]
                m = self.meta[s]
                src = min(int(round(c / loguniform(*self.scale_range))), m["val_row_start"], m["width"])
                y = random.randint(0, m["val_row_start"] - src)
                x = random.randint(0, m["width"] - src)
                lab = np.asarray(self._arrays(s)[1][y:y + src, x:x + src])
                if (lab == IGNORE).mean() < 0.5:
                    break
        else:
            s, x, y, src = self.items[i]
            lab = np.asarray(self._arrays(s)[1][y:y + src, x:x + src])
        img = np.asarray(self._arrays(s)[0][y:y + src, x:x + src])
        img, lab = resize_pair(img, lab, c, c)
        if self.split == "train":
            img, lab = geometric(img, lab)
            img = photometric(img)
        return to_tensors(img, lab)


# ---------------------------------------------------------------- external tile sources
# Scale ranges per source (s = output px / source px). Sources at 0.075-0.1 m
# are zoomed out up to ~4-6x; coarse sources (0.3-0.6 m) are only mildly
# zoomed, so all contexts together cover roughly 0.075-0.6 m per pixel.
SOURCE_SCALES = {"bonai": (0.6, 1.5), "whu_sat1": (0.6, 1.5), "opencities": (0.17, 1.0),
                 "rid": (0.25, 1.0)}  # RID 0.1 m -> 0.1-0.4 m/px, the Dhaka screenshot range


class TileCrops(Dataset):
    """Random-scale crops from a converted external source (data/ext/<source>)."""

    def __init__(self, source, split="train", crop=384, scale_range=None, length=2000, max_val_windows=4):
        with open(os.path.join(DATA, "ext", source, "index.json")) as f:
            meta = json.load(f)
        self.source, self.split, self.crop = source, split, crop
        self.scale_range = scale_range or SOURCE_SCALES[source]
        self.tiles = [t for t in meta["tiles"] if t["split"] == split]
        self.length = length
        if split != "train":  # fixed windows at the middle of the scale range
            s = math.sqrt(self.scale_range[0] * self.scale_range[1])
            self.items = []
            for t in self.tiles:
                h, w = cv2.imread(t["lab"], cv2.IMREAD_GRAYSCALE).shape
                src = min(int(round(crop / s)), h, w)
                win = [(y, x) for y in range(0, h - src + 1, src) for x in range(0, w - src + 1, src)]
                for y, x in win[:max_val_windows]:
                    self.items.append((t, y, x, src))

    def __len__(self):
        return self.length if self.split == "train" else len(self.items)

    def _read(self, t):
        img = cv2.cvtColor(cv2.imread(t["img"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return img, cv2.imread(t["lab"], cv2.IMREAD_GRAYSCALE)

    def __getitem__(self, i):
        c = self.crop
        if self.split == "train":
            img, lab = self._read(random.choice(self.tiles))
            h, w = lab.shape
            src = int(round(c / loguniform(*self.scale_range)))
            if src <= min(h, w):
                y, x = random.randint(0, h - src), random.randint(0, w - src)
                img, lab = img[y:y + src, x:x + src], lab[y:y + src, x:x + src]
                img, lab = resize_pair(img, lab, c, c)
            else:  # zoom-out beyond the tile: shrink the whole tile and pad
                s = c / src
                img, lab = resize_pair(img, lab, max(1, round(w * s)), max(1, round(h * s)))
                ph, pw = max(0, c - lab.shape[0]), max(0, c - lab.shape[1])
                img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
                lab = cv2.copyMakeBorder(lab, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
                img, lab = img[:c, :c], lab[:c, :c]
            img, lab = geometric(img, lab)
            img = photometric(img)
        else:
            t, y, x, src = self.items[i]
            img, lab = self._read(t)
            img, lab = resize_pair(img[y:y + src, x:x + src], lab[y:y + src, x:x + src], c, c)
        return to_tensors(img, lab)


class MultiContext(Dataset):
    """Each sample first picks a context (equal weights by default), then a
    random crop from it, so a large source cannot dominate a small one."""

    def __init__(self, datasets, weights=None, length=4000):
        self.datasets = datasets
        self.weights = weights or [1.0] * len(datasets)
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        d = random.choices(self.datasets, weights=self.weights)[0]
        return d[random.randrange(len(d))]


# ---------------------------------------------------------------- Dhaka
def dhaka_split(name="main"):
    """name: 'main'  -> grouped 80/10/10 split of all 237 images (final results);
             'cvK'   -> grouped 5-fold CV, fold K (K = 0..4) is the test set;
             'paper' -> the submitted paper's split (171/43/22), kept for reference."""
    if name.endswith("_207"):  # same split with the 30 removed images (data/worst30_ftA.txt) taken out
        drop = set(open(os.path.join(DATA, "worst30_ftA.txt")).read().split())
        return tuple([n for n in part if n not in drop] for part in dhaka_split(name[:-4]))
    with open(os.path.join(DATA, "dhaka_split.json")) as f:
        sp = json.load(f)
    if name == "paper":
        return sp["train"], sp["val"], sp["test"]
    s = sp["main"] if name == "main" else sp["grouped_cv"][int(name[2:])]
    return s["train"], s["val"], s["test"]


def load_dhaka(names, height=False):
    """Returns [(name, RGB uint8 image, label uint8 {0,1})] at native resolution.
    height=True: the image gets 2 more channels, relative height and slope (data/height, precompute_height.py)."""
    out = []
    for n in names:
        num = re.findall(r"\d+", n)[-1]
        img = cv2.cvtColor(cv2.imread(os.path.join(DHAKA_DIR, "images", f"image{num}.png")), cv2.COLOR_BGR2RGB)
        if height:
            img = np.concatenate([img, np.load(os.path.join(DATA, "height", f"image{num}.npy"))], -1)
        m = cv2.imread(os.path.join(DHAKA_DIR, "masks", f"mask{num}.png"), cv2.IMREAD_GRAYSCALE)
        out.append((n, img, (m > 127).astype(np.uint8)))
    return out


class DhakaCrops(Dataset):
    """Random-scale crops from native-resolution Dhaka images.
    Zoom varied between screenshots, so a wide scale range (0.5-1.5) is used."""

    def __init__(self, names, crop=384, scale_range=(0.5, 1.5), repeats=4, height=False, aug="mild"):
        self.items = load_dhaka(names, height)
        self.aug = aug
        self.crop, self.scale_range = crop, scale_range
        self.length = len(self.items) * repeats

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        c = self.crop
        _, img, lab = self.items[i % len(self.items)]
        s = loguniform(*self.scale_range)
        h, w = lab.shape
        img, lab = resize_pair(img, lab, max(1, round(w * s)), max(1, round(h * s)))
        ph, pw = max(0, c - lab.shape[0]), max(0, c - lab.shape[1])
        if ph or pw:  # small image after zoom-out: pad, and ignore the padding in the loss
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            lab = cv2.copyMakeBorder(lab, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
        y = random.randint(0, lab.shape[0] - c)
        x = random.randint(0, lab.shape[1] - c)
        img, lab = img[y:y + c, x:x + c], lab[y:y + c, x:x + c]
        img, lab = geometric(img, lab)
        def look(rgb):
            rgb = np.ascontiguousarray(rgb)
            if self.aug == "strong":
                rgb = appearance_strong(rgb)
            return photometric(rgb)

        if img.shape[-1] > 3:  # colour changes on RGB only; height and slope stay as they are
            img = np.concatenate([look(img[..., :3]), img[..., 3:]], -1)
        else:
            img = look(img)
        return to_tensors(img, lab)


# ==================================================================================================
# PART 8 / 22 · The network: MSRoofNet and the height branch
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\model.py
# ==================================================================================================

"""Multi-scale ResNet50-U-Net for usable-rooftop segmentation.

Every multi-scale part can be switched off, so one class gives every row of
the ablation table:

    MSRoofNet(dilate=False, aspp=False, msf=False, deep_sup=False)
        -> the original ResNet50-U-Net of the submitted paper (re-implemented)
    MSRoofNet()  (all on)
        -> the proposed multi-scale model

Parts
-----
dilate   : the last ResNet stage uses dilation 2 instead of stride 2, so the
           deepest features stay at 1/16 of the input instead of 1/32. Small
           roof objects (water tanks, stair rooms) keep more pixels.
aspp     : Atrous Spatial Pyramid Pooling on the deepest features. Four
           parallel branches look at each position with different receptive
           fields (1x1, and 3x3 with dilation 6, 12, 18) plus one branch that
           pools the whole crop. The model can then judge an object against
           the roof and the roof against its surroundings.
msf      : multi-scale fusion head. The decoder produces maps at 1/16, 1/8,
           1/4, 1/2 and full resolution. Instead of predicting only from the
           last one, all five are projected, upsampled to full size,
           concatenated and fused, so coarse context and fine edges both reach
           the output.
deep_sup : extra prediction heads at 1/8 and 1/4 resolution, trained with
           their own loss. They give the middle of the network a direct
           training signal, which steadies training on small datasets.
roof_head: a second 1x1 output head ("roof") next to the main "usable" head,
           used for rehearsal during Dhaka fine-tuning: global-context crops
           keep training the roof head while Dhaka crops train the usable
           head, so the shared layers keep their multi-city roof knowledge.
           Off by default; the main output is unchanged either way.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def conv_bn_relu(cin, cout, k=3, dilation=1):
    pad = dilation * (k // 2)
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=pad, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


def conv_block(cin, cout):
    """Two 3x3 conv-BN-ReLU layers, as in the original Keras decoder."""
    return nn.Sequential(conv_bn_relu(cin, cout), conv_bn_relu(cout, cout))


class ASPP(nn.Module):
    def __init__(self, cin, cout=256, rates=(6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([conv_bn_relu(cin, cout, k=1)] +
                                      [conv_bn_relu(cin, cout, k=3, dilation=r) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, cout, 1, bias=False),
                                  nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.project = nn.Sequential(conv_bn_relu(cout * (len(rates) + 2), cout, k=1), nn.Dropout(0.1))

    def forward(self, x):
        feats = [b(x) for b in self.branches]
        g = F.interpolate(self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat(feats + [g], dim=1))


class DecoderBlock(nn.Module):
    """Upsample to the skip's size (no-op if equal), concatenate, conv block."""

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.block = conv_block(cin + cskip, cout)

    def forward(self, x, skip):
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


def conv_bn_relu_s2(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def zero_conv(cin, cout):
    """1x1 conv that starts at exactly zero, so a new branch adds nothing until training finds it useful."""
    c = nn.Conv2d(cin, cout, 1)
    nn.init.zeros_(c.weight)
    nn.init.zeros_(c.bias)
    return c


class HeightBranch(nn.Module):
    """Small CNN on the 2 height channels (relative height, slope) from a monocular depth model.
    Its features are added to the decoder skips (1/16 ... 1/2) and to the final full-resolution features
    through zero-initialised 1x1 convs. The pretrained RGB encoder is untouched, and at the start of
    training the network gives exactly the output of the RGB-only model."""

    def __init__(self, cin=2, skip_widths=(64, 256, 512, 1024), c_feat=64):
        super().__init__()
        self.l1 = conv_block(cin, 32)                                                    # 1/1
        self.l2 = nn.Sequential(conv_bn_relu_s2(32, 64), conv_bn_relu(64, 64))           # 1/2
        self.l4 = nn.Sequential(conv_bn_relu_s2(64, 128), conv_bn_relu(128, 128))        # 1/4
        self.l8 = nn.Sequential(conv_bn_relu_s2(128, 128), conv_bn_relu(128, 128, dilation=2))  # 1/8
        self.l16 = nn.Sequential(conv_bn_relu_s2(128, 128), conv_bn_relu(128, 128, dilation=2),
                                 conv_bn_relu(128, 128, dilation=4))                      # 1/16, wide context
        self.to_feat = zero_conv(32, c_feat)
        self.to_skip = nn.ModuleList([zero_conv(c, w) for c, w in zip((64, 128, 128, 128), skip_widths)])

    def forward(self, h):
        f1 = self.l1(h)
        f2 = self.l2(f1)
        f4 = self.l4(f2)
        f8 = self.l8(f4)
        f16 = self.l16(f8)
        return self.to_feat(f1), [p(f) for p, f in zip(self.to_skip, (f2, f4, f8, f16))]


def _add(x, y):
    if y.shape[-2:] != x.shape[-2:]:
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return x + y


class MSRoofNet(nn.Module):
    def __init__(self, dilate=True, aspp=True, msf=True, deep_sup=True, pretrained=True,
                 aspp_rates=(6, 12, 18), roof_head=False, height=False):
        super().__init__()
        self.config = dict(dilate=dilate, aspp=aspp, msf=msf, deep_sup=deep_sup,
                           aspp_rates=list(aspp_rates), roof_head=roof_head, height=height)
        self.eval_output = "usable"  # which head eval mode returns: "usable" or "roof"
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        r = torchvision.models.resnet50(weights=weights, replace_stride_with_dilation=[False, False, dilate])
        # Encoder: same tap points as the Keras model
        # (conv1_relu, conv2_block3_out, conv3_block4_out, conv4_block6_out, conv5_block3_out)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)   # 1/2,  64 ch
        self.pool = r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        # layer1 1/4 256 ch | layer2 1/8 512 | layer3 1/16 1024 | layer4 1/32 (1/16 if dilate) 2048

        if aspp:
            self.center = ASPP(2048, 256, aspp_rates)
            c_center = 256
        else:
            self.center = nn.Identity()
            c_center = 2048

        dec = [512, 256, 128, 64]  # same widths as the original decoder
        self.dec1 = DecoderBlock(c_center, 1024, dec[0])  # -> 1/16
        self.dec2 = DecoderBlock(dec[0], 512, dec[1])     # -> 1/8
        self.dec3 = DecoderBlock(dec[1], 256, dec[2])     # -> 1/4
        self.dec4 = DecoderBlock(dec[2], 64, dec[3])      # -> 1/2
        self.dec5 = conv_block(dec[3], 32)                # -> 1/1 (after upsampling)

        if msf:
            widths = dec + [32]
            self.msf_proj = nn.ModuleList([conv_bn_relu(c, 32, k=1) for c in widths])
            self.msf_fuse = conv_block(32 * len(widths), 64)
            c_feat = 64
        else:
            c_feat = 32
        self.head = nn.Conv2d(c_feat, 1, 1)
        if roof_head:
            self.roof_head = nn.Conv2d(c_feat, 1, 1)

        if deep_sup:
            self.aux8 = nn.Conv2d(dec[1], 1, 1)   # on the 1/8 decoder map
            self.aux4 = nn.Conv2d(dec[2], 1, 1)   # on the 1/4 decoder map
        if height:
            self.height_branch = HeightBranch(2, (64, 256, 512, 1024), c_feat)

    def encoder_parameters(self):
        for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from m.parameters()

    def head_names(self):
        """Parameter-name prefixes of the output heads (excluded from L2-SP)."""
        return ("head.", "roof_head.", "aux8.", "aux4.")

    def forward(self, x):
        size = x.shape[-2:]
        use_h = self.config.get("height", False)
        if use_h:
            x, hx = x[:, :3], x[:, 3:5]
        s2 = self.stem(x)
        s4 = self.layer1(self.pool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        deep = self.layer4(s16)
        if use_h:  # height features join the decoder skips only; the RGB encoder path is unchanged
            h_feat, (h2, h4, h8, h16) = self.height_branch(hx)
            s2, s4, s8, s16 = _add(s2, h2), _add(s4, h4), _add(s8, h8), _add(s16, h16)

        d16 = self.dec1(self.center(deep), s16)
        d8 = self.dec2(d16, s8)
        d4 = self.dec3(d8, s4)
        d2 = self.dec4(d4, s2)
        d1 = self.dec5(F.interpolate(d2, size=size, mode="bilinear", align_corners=False))

        if self.config["msf"]:
            maps = [d16, d8, d4, d2, d1]
            proj = [F.interpolate(p(m), size=size, mode="bilinear", align_corners=False)
                    if m.shape[-2:] != size else p(m) for p, m in zip(self.msf_proj, maps)]
            feat = self.msf_fuse(torch.cat(proj, dim=1))
        else:
            feat = d1
        if use_h:
            feat = _add(feat, h_feat)
        logits = self.head(feat)
        has_roof = self.config.get("roof_head", False)

        if self.training:
            out = {"out": logits,
                   "aux": [self.aux8(d8), self.aux4(d4)] if self.config["deep_sup"] else []}
            if has_roof:
                out["roof"] = self.roof_head(feat)
            return out
        if self.eval_output == "roof" and has_roof:
            return self.roof_head(feat)
        return logits


# Named variants for the ablation table
VARIANTS = {
    "unet":          dict(dilate=False, aspp=False, msf=False, deep_sup=False),  # original paper model
    "unet_os16":     dict(dilate=True,  aspp=False, msf=False, deep_sup=False),
    "unet_aspp":     dict(dilate=True,  aspp=True,  msf=False, deep_sup=False),
    "unet_aspp_msf": dict(dilate=True,  aspp=True,  msf=True,  deep_sup=False),
    "msroofnet":     dict(dilate=True,  aspp=True,  msf=True,  deep_sup=True),   # proposed
}



def build_model(variant="msroofnet", pretrained=True, roof_head=False, height=False):
    return MSRoofNet(pretrained=pretrained, roof_head=roof_head, height=height, **VARIANTS[variant])


def load_checkpoint(path, device="cuda"):
    """Rebuild a trained model from its checkpoint (handles the optional roof head)."""
    ck = torch.load(path, map_location=device)
    m = build_model(ck["variant"], pretrained=False, roof_head=ck.get("roof_head", False),
                    height=ck.get("args", {}).get("height", False)).to(device)
    m.load_state_dict(ck["model"])
    return m.eval(), ck


if __name__ == "__main__":
    for name in VARIANTS:
        m = build_model(name, pretrained=False).eval()
        n = sum(p.numel() for p in m.parameters()) / 1e6
        with torch.no_grad():
            y = m(torch.randn(1, 3, 384, 384))
        print(f"{name:14s} params {n:6.1f} M  output {tuple(y.shape)}")


# ==================================================================================================
# PART 9 / 22 · Loss, metrics and full-image inference
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\engine.py
# ==================================================================================================

"""Loss, metrics and full-image (sliding-window, multi-scale) inference."""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from datasets import IGNORE, normalize, resize_img

AUX_WEIGHTS = (0.2, 0.4)  # deep supervision: 1/8 map, 1/4 map


# ---------------------------------------------------------------- loss
def seg_loss(logits, target, weight=None, ohem=0.0):
    """BCE + soft Dice over valid (non-ignore) pixels. logits Bx1xHxW, target BxHxW uint8.
    weight (BxHxW, optional): per-pixel BCE weight. ohem > 0: add the mean BCE of the hardest ohem share of pixels."""
    logits = logits[:, 0].float()
    valid = (target != IGNORE).float()
    t = (target == 1).float()
    bce_px = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    w = valid if weight is None else valid * weight
    bce = (bce_px * w).sum() / w.sum().clamp(min=1.0)
    if ohem > 0:
        v = bce_px[valid > 0]
        if v.numel():
            k = max(1, int(ohem * v.numel()))
            bce = bce + v.topk(k).values.mean()
    p = torch.sigmoid(logits) * valid
    inter = (p * t).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (p.sum() + (t * valid).sum() + 1.0)
    return bce + dice


def total_loss(out, target, weight=None, ohem=0.0):
    loss = seg_loss(out["out"], target, weight, ohem)
    for w, a in zip(AUX_WEIGHTS, out["aux"]):
        a = F.interpolate(a.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
        loss = loss + w * seg_loss(a, target, weight)
    return loss


def pixel_weights(x, y, edge_weight=0.0, ground_penalty=0.0, band=7, low=0.35):
    """Experiment B: extra weight in a band around label edges. Experiment C: extra weight on non-usable
    pixels that are low in the relative height map (input channel 3). Returns None if both are off."""
    if edge_weight <= 0 and ground_penalty <= 0:
        return None
    w = torch.ones(y.shape, device=y.device, dtype=torch.float32)
    if edge_weight > 0:
        t = (y == 1).float()[:, None]
        dil = F.max_pool2d(t, band, 1, band // 2)
        ero = -F.max_pool2d(-t, band, 1, band // 2)
        w = w + edge_weight * (dil - ero)[:, 0]
    if ground_penalty > 0 and x.shape[1] > 3:
        h = x[:, 3].float() * 0.25 + 0.5  # undo the input scaling -> relative height 0-1
        w = w + ground_penalty * ((h < low) & (y == 0)).float()
    return w


# ---------------------------------------------------------------- metrics
def counts(pred, gt):
    """pred bool array, gt uint8 {0,1,255} -> (tp, fp, fn, tn) for the usable class."""
    v = gt != IGNORE
    p, g = pred[v], gt[v] == 1
    tp = int(np.sum(p & g)); fp = int(np.sum(p & ~g)); fn = int(np.sum(~p & g)); tn = int(np.sum(~p & ~g))
    return tp, fp, fn, tn


def metrics_from_counts(tp, fp, fn, tn):
    eps = 1e-9
    m = {}
    # usable roof (positive class)
    m["iou_usable"] = tp / (tp + fp + fn + eps)
    m["precision_usable"] = tp / (tp + fp + eps)
    m["recall_usable"] = tp / (tp + fn + eps)
    m["f1_usable"] = 2 * tp / (2 * tp + fp + fn + eps)
    # not usable (negative class: obstacles, other roof parts, ground, vegetation)
    m["iou_nonusable"] = tn / (tn + fn + fp + eps)
    m["precision_nonusable"] = tn / (tn + fn + eps)
    m["recall_nonusable"] = tn / (tn + fp + eps)
    m["f1_nonusable"] = 2 * tn / (2 * tn + fn + fp + eps)
    m["miou"] = (m["iou_usable"] + m["iou_nonusable"]) / 2
    n = tp + fp + fn + tn
    m["pixel_accuracy"] = (tp + tn) / (n + eps)
    m["usable_fraction_gt"] = (tp + fn) / (n + eps)  # accuracy of an all-"not usable" guess = 1 - this
    den = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps
    m["mcc"] = (tp * tn - fp * fn) / den
    return m


# ---------------------------------------------------------------- inference
def _weight(window):
    """Tile weight that is highest in the centre, so tile borders blend smoothly."""
    r = 1.0 - np.abs(np.linspace(-1, 1, window))
    w = np.outer(r, r)
    return np.maximum(w, 0.05).astype(np.float32)


@torch.no_grad()
def _predict_one_scale(model, img, window, stride, flips, device, batch=8):
    H, W = img.shape[:2]
    ph, pw = max(0, window - H), max(0, window - W)
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    Hp, Wp = img.shape[:2]
    ys = list(range(0, Hp - window + 1, stride))
    xs = list(range(0, Wp - window + 1, stride))
    if ys[-1] != Hp - window:
        ys.append(Hp - window)
    if xs[-1] != Wp - window:
        xs.append(Wp - window)
    x_full = torch.from_numpy(normalize(img)).to(device)
    wgt = torch.from_numpy(_weight(window)).to(device)
    acc = torch.zeros(Hp, Wp, device=device)
    cnt = torch.zeros(Hp, Wp, device=device)
    coords = [(y, x) for y in ys for x in xs]
    for i in range(0, len(coords), batch):
        cc = coords[i:i + batch]
        tiles = torch.stack([x_full[:, y:y + window, x:x + window] for y, x in cc])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prob = torch.sigmoid(model(tiles).float())
            if flips:
                prob = prob + torch.sigmoid(model(tiles.flip(-1)).float()).flip(-1)
                prob = prob + torch.sigmoid(model(tiles.flip(-2)).float()).flip(-2)
                prob = prob / 3.0
        for (y, x), p in zip(cc, prob[:, 0]):
            acc[y:y + window, x:x + window] += p * wgt
            cnt[y:y + window, x:x + window] += wgt
    return (acc / cnt)[:H, :W].cpu().numpy()


def predict_full(model, img, scales=(1.0,), flips=False, window=384, stride=256, device="cuda"):
    """Probability map (HxW, float32) for a native-resolution RGB uint8 image.
    Multi-scale test-time augmentation: predict at each scale, resize back, average."""
    H, W = img.shape[:2]
    out = np.zeros((H, W), np.float32)
    for s in scales:
        im = img if s == 1.0 else resize_img(
            img, max(1, round(W * s)), max(1, round(H * s)),
            cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        p = _predict_one_scale(model, im, window, stride, flips, device)
        if s != 1.0:
            p = cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)
        out += p
    return out / len(scales)


# ==================================================================================================
# PART 10 / 22 · Training loop
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\train.py
# ==================================================================================================

"""Train one model variant on AIRS (phase 1) or Dhaka (phase 2).

Phase 1 (roof pretraining, Christchurch):
    python train.py --data airs --variant msroofnet --out runs/p1_msroofnet
Phase 2 (usable-area fine-tuning, Dhaka, paper split):
    python train.py --data dhaka --variant msroofnet --init runs/p1_msroofnet/best.pt --out runs/p2_msroofnet

The best checkpoint is chosen on the VALIDATION set only. The test images
are never loaded here; use evaluate.py for them.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from engine import pixel_weights
from datasets import AIRSCrops, DhakaCrops, MultiContext, TileCrops, dhaka_split, load_dhaka
from engine import counts, metrics_from_counts, predict_full, seg_loss, total_loss
from model import VARIANTS, build_model


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["airs", "multi", "dhaka"], required=True)
    p.add_argument("--sources", default="airs,bonai,whu_sat1,opencities",
                   help="contexts for --data multi (equal sampling weight each)")
    p.add_argument("--variant", choices=list(VARIANTS), default="msroofnet")
    p.add_argument("--init", default=None, help="checkpoint to start from (phase 1 result)")
    p.add_argument("--split", default="paper", help="Dhaka split: paper | cv0..cv4")
    p.add_argument("--height", action="store_true",
                   help="Dhaka only: add relative height + slope (data/height) through a zero-initialised side branch")
    p.add_argument("--aug", choices=["mild", "strong"], default="mild",
                   help="Dhaka appearance augmentation; strong = experiment A (hue, shadows, stains, blur)")
    p.add_argument("--edge-weight", type=float, default=0.0, help="experiment B: extra loss weight near label edges")
    p.add_argument("--ohem", type=float, default=0.0, help="experiment B: hard-pixel share added to the loss, e.g. 0.25")
    p.add_argument("--ground-penalty", type=float, default=0.0,
                   help="experiment C: extra loss weight on non-usable pixels that are low in the height map")
    p.add_argument("--exclude", default=None,
                   help="text file of Dhaka image names to drop from train and val (test sets unchanged)")
    p.add_argument("--train-frac", type=float, default=1.0,
                   help="learning curve: keep this random share of the Dhaka training images "
                        "(repeats scaled up so steps per epoch stay the same); val/test unchanged")
    p.add_argument("--log-train", action="store_true",
                   help="Dhaka only: after every epoch also score the full training images, and log the same "
                        "full-image loss (BCE + Dice) for training and validation (for train-vs-val curves)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--samples", type=int, default=2000, help="AIRS crops per epoch")
    p.add_argument("--repeats", type=int, default=4, help="Dhaka crops per image per epoch")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--crop", type=int, default=384)
    p.add_argument("--scale-min", type=float, default=None)
    p.add_argument("--scale-max", type=float, default=None)
    p.add_argument("--lr", type=float, default=3e-4, help="decoder / new-module learning rate")
    p.add_argument("--enc-lr-mult", type=float, default=0.1, help="encoder lr = lr * this")
    p.add_argument("--freeze-encoder", action="store_true",
                   help="keep the encoder frozen (weights and BatchNorm statistics) for the whole run")
    p.add_argument("--freeze-epochs", type=int, default=0,
                   help="gradual unfreezing: encoder frozen for the first N epochs, then trained")
    p.add_argument("--rehearsal", type=float, default=0.0,
                   help="Dhaka only: share of each batch drawn from the global contexts (roof labels), "
                        "trained through a separate roof head, e.g. 0.25")
    p.add_argument("--roof-weight", type=float, default=0.5, help="loss weight of the rehearsal roof head")
    p.add_argument("--l2sp", type=float, default=0.0,
                   help="L2-SP strength: pull shared weights toward the --init weights (Li et al. 2018)")
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=float, default=1.0, help="warm-up epochs")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop each epoch after N steps")
    p.add_argument("--out", required=True)
    return p.parse_args()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def validate(model, args, val_obj, device):
    model.eval()
    tp = fp = fn = tn = 0
    if args.data != "dhaka":
        for x, y in val_obj:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prob = torch.sigmoid(model(x.to(device, non_blocking=True)).float())[:, 0]
            c = counts((prob > 0.5).cpu().numpy(), y.numpy())
            tp += c[0]; fp += c[1]; fn += c[2]; tn += c[3]
    else:
        for _, img, lab in val_obj:  # full native images, single scale, no flips
            prob = predict_full(model, img, window=args.crop, stride=args.crop * 2 // 3, device=device)
            c = counts(prob > 0.5, lab)
            tp += c[0]; fp += c[1]; fn += c[2]; tn += c[3]
    return metrics_from_counts(tp, fp, fn, tn)


@torch.no_grad()
def score_full(model, args, items, device):
    """Pooled metrics plus mean per-image BCE + Dice loss on full images (same settings as validate)."""
    model.eval()
    tp = fp = fn = tn = 0
    losses = []
    for _, img, lab in items:
        prob = predict_full(model, img, window=args.crop, stride=args.crop * 2 // 3, device=device)
        c = counts(prob > 0.5, lab)
        tp += c[0]; fp += c[1]; fn += c[2]; tn += c[3]
        p = np.clip(prob.astype(np.float64), 1e-6, 1 - 1e-6)
        y = (lab > 0).astype(np.float64)
        bce = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        losses.append(bce + dice)
    return metrics_from_counts(tp, fp, fn, tn) | {"loss": float(np.mean(losses))}


def main():
    args = parse()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    # TF32 set explicitly so results do not depend on what other code enabled it
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    if args.data == "airs":
        smin, smax = args.scale_min or 0.25, args.scale_max or 1.0
        train_ds = AIRSCrops("train", args.crop, (smin, smax), length=args.samples)
        val_obj = DataLoader(AIRSCrops("val", args.crop), batch_size=16, num_workers=2)
    elif args.data == "multi":
        smin, smax = args.scale_min or 0.25, args.scale_max or 1.0  # AIRS range; others use SOURCE_SCALES
        tr, va = [], []
        for s in args.sources.split(","):
            if s == "airs":
                tr.append(AIRSCrops("train", args.crop, (smin, smax), length=args.samples))
                va.append(AIRSCrops("val", args.crop))
            else:
                tr.append(TileCrops(s, "train", args.crop, length=args.samples))
                va.append(TileCrops(s, "val", args.crop))
        train_ds = MultiContext(tr, length=args.samples)
        val_obj = DataLoader(ConcatDataset(va), batch_size=16, num_workers=2)
        print("contexts:", {s: len(v) for s, v in zip(args.sources.split(","), va)}, "val windows")
    else:
        # wide zoom range: Google Earth views from the 10 m to the 100 m scale bar (~7-10x)
        smin, smax = args.scale_min or 0.3, args.scale_max or 2.0
        tr_names, va_names, _ = dhaka_split(args.split)
        if args.exclude:
            drop = set(open(args.exclude).read().split())
            n0 = len(tr_names) + len(va_names)
            tr_names = [n for n in tr_names if n not in drop]
            va_names = [n for n in va_names if n not in drop]
            print(f"--exclude: dropped {n0 - len(tr_names) - len(va_names)} train/val images")
        reps = args.repeats
        if args.train_frac < 1.0:
            n_all = len(tr_names)
            keep = max(1, round(args.train_frac * n_all))
            tr_names = sorted(np.random.default_rng(args.seed).choice(sorted(tr_names), keep, replace=False).tolist())
            reps = max(1, round(args.repeats * n_all / keep))
            print(f"--train-frac {args.train_frac}: {keep}/{n_all} training images, repeats {reps}")
        train_ds = DhakaCrops(tr_names, args.crop, (smin, smax), repeats=reps, height=args.height,
                              aug=args.aug)
        val_obj = load_dhaka(va_names, args.height)
        train_full = load_dhaka(tr_names, args.height) if args.log_train else None
    # rehearsal: part of every batch comes from the global contexts (roof labels)
    g_batch = int(round(args.batch * args.rehearsal)) if args.data == "dhaka" else 0
    train_dl = DataLoader(train_ds, batch_size=args.batch - g_batch, shuffle=True, num_workers=args.workers,
                          drop_last=True, pin_memory=True, persistent_workers=args.workers > 0)
    glob_iter = None
    if g_batch:
        gtr = []
        for s in args.sources.split(","):
            gtr.append(AIRSCrops("train", args.crop, (0.25, 1.0), length=10 ** 6) if s == "airs"
                       else TileCrops(s, "train", args.crop, length=10 ** 6))
        glob_dl = DataLoader(MultiContext(gtr, length=10 ** 7), batch_size=g_batch, num_workers=4,
                             drop_last=True, pin_memory=True, persistent_workers=True)
        glob_iter = iter(glob_dl)
        print(f"rehearsal: {args.batch - g_batch} Dhaka + {g_batch} global crops per batch "
              f"(contexts {args.sources}), roof-head weight {args.roof_weight}")

    roof_head = g_batch > 0
    model = build_model(args.variant, pretrained=args.init is None, roof_head=roof_head,
                        height=args.height).to(device)
    ref = None
    if args.init:
        ck = torch.load(args.init, map_location=device)
        assert ck["variant"] == args.variant, f"init is {ck['variant']}, training {args.variant}"
        missing, _ = model.load_state_dict(ck["model"], strict=False)
        assert all(k.startswith(("roof_head.", "height_branch.")) for k in missing), missing
        if roof_head and "roof_head.weight" not in ck["model"]:
            # the pretrained "roof" head starts as an exact copy of the Stage 1 roof output
            model.roof_head.load_state_dict(model.head.state_dict())
        print(f"initialised from {args.init} (epoch {ck['epoch']}, val {ck['val']['iou_usable']:.4f})")
        if args.l2sp > 0:  # reference weights for L2-SP (shared layers only, heads excluded)
            ref = {n: p.detach().clone() for n, p in model.named_parameters()
                   if not n.startswith(model.head_names())}
            print(f"L2-SP on {len(ref)} tensors, strength {args.l2sp}")

    enc = set(id(p) for p in model.encoder_parameters())
    groups = [{"params": [p for p in model.parameters() if id(p) in enc], "lr": args.lr * args.enc_lr_mult},
              {"params": [p for p in model.parameters() if id(p) not in enc], "lr": args.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    steps_per_epoch = args.max_steps or len(train_dl)
    total, warm = args.epochs * steps_per_epoch, int(args.warmup * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm
        else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args) | {"scale_range": [smin, smax], "train_items": len(train_ds),
                                "val_items": len(val_obj.dataset) if args.data != "dhaka" else len(val_obj)},
                  f, indent=1)
    encoder_modules = [model.stem, model.layer1, model.layer2, model.layer3, model.layer4]

    def set_encoder_frozen(frozen):
        for p_ in model.encoder_parameters():
            p_.requires_grad_(not frozen)

    history, best, bad = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        frozen = args.freeze_encoder or epoch <= args.freeze_epochs
        set_encoder_frozen(frozen)
        model.train()
        if frozen:  # frozen encoder also keeps its BatchNorm statistics fixed
            for m in encoder_modules:
                m.eval()
        t0, run = time.time(), 0.0
        for step, (x, y) in enumerate(train_dl):
            if args.max_steps and step >= args.max_steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            nd = x.shape[0]
            if glob_iter is not None:
                gx, gy = next(glob_iter)
                x = torch.cat([x, gx.to(device, non_blocking=True)])
                gy = gy.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            if glob_iter is not None:
                # Dhaka crops -> usable head (+ deep supervision); global crops -> roof head
                loss = total_loss({"out": out["out"][:nd], "aux": [a[:nd] for a in out["aux"]]}, y)
                loss = loss + args.roof_weight * seg_loss(out["roof"][nd:], gy)
            else:
                pw = pixel_weights(x, y, args.edge_weight, args.ground_penalty)
                loss = total_loss(out, y, pw, args.ohem)
            if ref is not None:
                sq = sum(((p - ref[n]) ** 2).sum() for n, p in model.named_parameters() if n in ref)
                loss = loss + 0.5 * args.l2sp * sq
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            run += loss.item()
        train_loss = run / steps_per_epoch
        if args.log_train and args.data == "dhaka":
            val = score_full(model, args, val_obj, device)
            tr_full = score_full(model, args, train_full, device)
            val_loss = val.pop("loss")
            extra = {f"trainfull_{k}": v for k, v in tr_full.items()} | {"val_loss": val_loss}
        else:
            val, extra = validate(model, args, val_obj, device), {}
        rec = {"epoch": epoch, "train_loss": train_loss, "lr": opt.param_groups[1]["lr"], "encoder_frozen": frozen,
               "time_s": round(time.time() - t0, 1), **{f"val_{k}": v for k, v in val.items()}, **extra}
        history.append(rec)
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        improved = val["iou_usable"] > best
        if improved:
            best, bad = val["iou_usable"], 0
            torch.save({"model": model.state_dict(), "variant": args.variant, "epoch": epoch,
                        "roof_head": roof_head, "val": val, "args": vars(args)},
                       os.path.join(args.out, "best.pt"))
        else:
            bad += 1
        print(f"ep {epoch:3d} loss {train_loss:.4f} | val IoU {val['iou_usable']:.4f} mIoU {val['miou']:.4f} "
              f"F1 {val['f1_usable']:.4f} MCC {val['mcc']:.4f} | {rec['time_s']}s{'  *' if improved else ''}",
              flush=True)
        if bad >= args.patience:
            print(f"early stop: no val IoU gain for {args.patience} epochs")
            break
    print(f"best val IoU {best:.4f}")


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 11 / 22 · Evaluation on full Dhaka images
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\evaluate.py
# ==================================================================================================

"""Evaluate a checkpoint on full native-resolution Dhaka images.

    python evaluate.py --ckpt runs/p2_msroofnet/best.pt --set test --tta

Reports, pooled over all pixels of the set:
  per-class IoU / precision / recall / F1 (usable, not usable), mIoU,
  pixel accuracy, MCC, and the accuracy of a trivial all-"not usable" guess;
95 % bootstrap confidence intervals (resampling images, 2000 draws);
per-image usable area error in pixels (a per-image m2/px scale is still
needed to convert to m2 and kWh because the Google Earth zoom varied).
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
import torch

from datasets import DATA, dhaka_split, load_dhaka
from engine import counts, metrics_from_counts, predict_full
from model import load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--set", default="test", choices=["test", "val", "train", "solarscope"])
    p.add_argument("--split", default="main")
    p.add_argument("--tta", action="store_true", help="scales 0.75/1/1.25 + flips")
    p.add_argument("--scales", default=None, help="comma list, e.g. 0.5 or 0.4,0.5,0.6 (overrides --tta scales)")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--save-masks", action="store_true")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--tag", default=None, help="output folder name eval_<tag> (default from set/tta/scales)")
    a = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, ck = load_checkpoint(a.ckpt)
    crop = ck["args"]["crop"]

    city_of = {}
    if a.set == "solarscope":  # external test: Dhaka (Mohakhali) + Vijayawada drone tiles, 0.1 m
        with open(os.path.join(DATA, "ext", "solarscope", "index.json")) as f:
            tiles = json.load(f)["tiles"]
        items = []
        for t in tiles:
            n = os.path.basename(t["img"])[:-4]
            items.append((n, cv2.cvtColor(cv2.imread(t["img"]), cv2.COLOR_BGR2RGB),
                          cv2.imread(t["lab"], cv2.IMREAD_GRAYSCALE)))
            city_of[n] = t["city"]
    else:
        tr, va, te = dhaka_split(a.split)
        items = load_dhaka({"test": te, "val": va, "train": tr}[a.set], ck["args"].get("height", False))
    scales, flips = ((0.75, 1.0, 1.25), True) if a.tta else ((1.0,), False)
    if a.scales:
        scales = tuple(float(s) for s in a.scales.split(","))
    tag = f"{a.set}{'_tta' if a.tta else ''}{'_s' + a.scales.replace(',', '-') if a.scales else ''}"
    if a.tag:
        tag = a.tag[5:] if a.tag.startswith("eval_") else a.tag
    out_dir = os.path.join(os.path.dirname(a.ckpt), f"eval_{tag}")
    os.makedirs(out_dir, exist_ok=True)

    rows, C = [], []
    for name, img, lab in items:
        prob = predict_full(model, img, scales, flips, window=crop, stride=crop * 2 // 3)
        pred = prob > a.threshold
        c = counts(pred, lab)
        C.append(c)
        m = metrics_from_counts(*c)
        gt_px, pr_px = c[0] + c[2], c[0] + c[1]
        rows.append({"image": name, "height": lab.shape[0], "width": lab.shape[1],
                     "iou_usable": round(m["iou_usable"], 4), "f1_usable": round(m["f1_usable"], 4),
                     "gt_usable_px": gt_px, "pred_usable_px": pr_px,
                     "area_error_pct": round(100 * (pr_px - gt_px) / max(gt_px, 1), 2)})
        if a.save_masks:
            ov = img.copy()
            ov[pred] = (0.55 * ov[pred] + 0.45 * np.array([255, 230, 0])).astype(np.uint8)
            edge = cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            ov[edge] = (255, 0, 255)  # ground-truth outline in magenta
            cv2.imwrite(os.path.join(out_dir, f"{name}_overlay.png"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))

    C = np.array(C, dtype=np.float64)
    pooled = metrics_from_counts(*C.sum(0))
    rng = np.random.default_rng(0)
    boots = [metrics_from_counts(*C[rng.integers(0, len(C), len(C))].sum(0)) for _ in range(a.boot)]
    ci = {k: [float(np.percentile([b[k] for b in boots], 2.5)), float(np.percentile([b[k] for b in boots], 97.5))]
          for k in pooled}
    per_img_iou = np.array([r["iou_usable"] for r in rows])
    gt = np.array([r["gt_usable_px"] for r in rows], float)
    pr = np.array([r["pred_usable_px"] for r in rows], float)
    npx = np.array([r["height"] * r["width"] for r in rows], float)
    ok = gt >= 0.01 * npx  # MAPE only where >= 1 % of the image is usable (avoids division by ~0)
    area = {"mape_pct": float(np.mean(np.abs(pr[ok] - gt[ok]) / gt[ok]) * 100),
            "mape_n_images": int(ok.sum()),
            "mean_signed_error_pct": float(np.mean((pr[ok] - gt[ok]) / gt[ok]) * 100),
            "r2": float(1 - np.sum((pr - gt) ** 2) / np.sum((gt - gt.mean()) ** 2)),
            "total_area_error_pct": float((pr.sum() - gt.sum()) / gt.sum() * 100)}
    by_city = {}
    for c in sorted(set(city_of.values())):
        idx = [i for i, r in enumerate(rows) if city_of[r["image"]] == c]
        by_city[c] = metrics_from_counts(*C[idx].sum(0)) | {"n_images": len(idx)}
    result = {"checkpoint": a.ckpt, "variant": ck["variant"], "set": a.set, "split": a.split,
              "by_city": by_city, "n_images": len(rows),
              "tta": a.tta, "threshold": a.threshold, "pooled": pooled, "ci95": ci,
              "per_image_iou_mean": float(per_img_iou.mean()), "per_image_iou_sd": float(per_img_iou.std(ddof=1)),
              "all_nonusable_baseline_accuracy": 1 - pooled["usable_fraction_gt"], "area": area}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(out_dir, "per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    P = pooled
    print(f"{ck['variant']} | {a.set} ({len(rows)} images) | TTA {a.tta}")
    for k in ["iou_usable", "iou_nonusable", "miou", "precision_usable", "recall_usable", "f1_usable",
              "f1_nonusable", "pixel_accuracy", "mcc"]:
        print(f"  {k:20s} {P[k]:.4f}  [{ci[k][0]:.4f}, {ci[k][1]:.4f}]")
    print(f"  all-'not usable' guess accuracy {1 - P['usable_fraction_gt']:.4f}")
    print(f"  per-image IoU {per_img_iou.mean():.4f} +/- {per_img_iou.std(ddof=1):.4f}")
    print(f"  area: MAPE {area['mape_pct']:.1f} %, total error {area['total_area_error_pct']:+.1f} %, R2 {area['r2']:.3f}")
    for c, m in by_city.items():
        print(f"  {c:12s} ({m['n_images']} tiles) IoU {m['iou_usable']:.4f} F1 {m['f1_usable']:.4f} MCC {m['mcc']:.4f}")
    print(f"  saved to {out_dir}")


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 12 / 22 · RGB model vs RGB + height model (5-fold CV)
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\compare_height.py
# ==================================================================================================

"""RGB model A (xA) vs RGB + height model A (hA), 5-fold grouped CV on the 207 images.

    python compare_height.py [--scale 0.75]

1. Overall: pooled IoU, fold mean +- SD, precision, recall, F1, area MAPE; paired bootstrap CI and Wilcoxon.
2. Where the false positives fall: every test image is predicted again by its fold model, and the
   false-positive pixels (predicted usable, labelled not usable) are split by the depth maps into
     low ground   : relative height < 0.35 (bottom third of the image's height range)
     steep (walls): slope > 0.25
     other        : the rest (mostly non-usable parts on roofs)
   reported as a share of all predicted-usable pixels. The zones come from the same depth model that
   hA sees, so they are a diagnostic of where errors fall, not an independent ground-truth class.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from datasets import dhaka_split, load_dhaka
from engine import predict_full
from model import load_checkpoint

LOW, STEEP = 0.35, 0.25


def per_image(prefix, tag):
    d = pd.concat([pd.read_csv(f"runs/{prefix}_cv{k}_msroofnet/{tag}/per_image.csv").assign(fold=k)
                   for k in range(5)])
    drop = set(open("data/worst30_ftA.txt").read().split())
    d = d[~d.image.isin(drop)].copy()
    g, p, i = d.gt_usable_px, d.pred_usable_px, d.iou_usable
    d["tp"] = i * (g + p) / (1 + i)
    d["fp"] = p - d.tp
    d["fn"] = g - d.tp
    return d.set_index("image").sort_index()


def summary(d):
    f = d.groupby("fold")[["tp", "fp", "fn"]].sum()
    iou = f.tp / (f.tp + f.fp + f.fn)
    P, R = f.tp / (f.tp + f.fp), f.tp / (f.tp + f.fn)
    tp, fp, fn = d.tp.sum(), d.fp.sum(), d.fn.sum()
    return {"pooled IoU": tp / (tp + fp + fn), "fold mean": iou.mean(), "fold SD": iou.std(),
            "precision": P.mean(), "recall": R.mean(), "F1": (2 * P * R / (P + R)).mean(),
            "area MAPE %": ((d.pred_usable_px / d.gt_usable_px - 1).abs() * 100).mean(),
            "imgs IoU>=0.8": int((d.iou_usable >= 0.8).sum())}


@torch.no_grad()
def fp_zones(prefix, scale):
    tot = {"pred": 0, "fp_low": 0, "fp_steep": 0, "fp_other": 0}
    for k in range(5):
        model, ck = load_checkpoint(f"runs/{prefix}_cv{k}_msroofnet/best.pt")
        _, _, te = dhaka_split(f"cv{k}_207")
        crop = ck["args"]["crop"]
        use_h = ck["args"].get("height", False)
        for (n, img5, lab) in load_dhaka(te, True):
            img = img5 if use_h else np.ascontiguousarray(img5[..., :3])
            pred = predict_full(model, img, (scale,), False, window=crop, stride=crop * 2 // 3) > 0.5
            h, s = img5[..., 3] / 255.0, img5[..., 4] / 255.0
            fp = pred & (lab == 0)
            low = h < LOW
            steep = (s > STEEP) & ~low
            tot["pred"] += int(pred.sum())
            tot["fp_low"] += int((fp & low).sum())
            tot["fp_steep"] += int((fp & steep).sum())
            tot["fp_other"] += int((fp & ~low & ~steep).sum())
    return {k: round(100 * v / tot["pred"], 2) for k, v in tot.items() if k != "pred"} | {"pred_px": tot["pred"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=0.75)
    ap.add_argument("--no-zones", action="store_true")
    a = ap.parse_args()
    tag = f"eval_test_s{a.scale:g}"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    x, h = per_image("xA", tag), per_image("hA", tag)
    assert list(x.index) == list(h.index) and len(x) == 207
    rows = {"RGB (xA)": summary(x), "RGB + height (hA)": summary(h)}
    print(f"== 5-fold grouped CV, 207 images, scale {a.scale} ==")
    print(pd.DataFrame(rows).T.round(4).to_string())

    rng = np.random.default_rng(0)
    idx = np.arange(len(x))
    pooled = lambda d: d.tp.sum() / (d.tp.sum() + d.fp.sum() + d.fn.sum())
    boots = [pooled(h.iloc[s]) - pooled(x.iloc[s]) for s in (rng.choice(idx, len(idx)) for _ in range(2000))]
    diff = h.iou_usable.values - x.iou_usable.values
    fx = x.groupby("fold").apply(pooled)
    fh = h.groupby("fold").apply(pooled)
    print(f"\nheight minus RGB: pooled IoU {pooled(h) - pooled(x):+.4f}, "
          f"95% CI ({np.percentile(boots, 2.5):+.4f}, {np.percentile(boots, 97.5):+.4f}), "
          f"Wilcoxon p {wilcoxon(diff).pvalue:.4f}, images better {int((diff > 0).sum())} / worse {int((diff < 0).sum())}, "
          f"folds better {int((fh > fx).sum())}/5")

    if not a.no_zones:
        print("\n== False positives by zone, % of all predicted-usable pixels ==")
        z = pd.DataFrame({"RGB (xA)": fp_zones("xA", a.scale), "RGB + height (hA)": fp_zones("hA", a.scale)}).T
        print(z.to_string())


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 13 / 22 · Summary tables across runs
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\summarize.py
# ==================================================================================================

"""Collect results of all runs into tables (main split + grouped 5-fold CV).

Pooled CV: every Dhaka image is in exactly one CV test fold, so the 5 per-fold per_image.csv files
cover all 237 images once. Pooled IoU sums intersections/unions over all images; paired tests compare
two settings image by image (Wilcoxon signed-rank) and fold by fold.
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
ev = sys.argv[1] if len(sys.argv) > 1 else "eval_test_tta"


def load(run, tag=ev):
    f = os.path.join(R, run, tag, "metrics.json")
    return json.load(open(f)) if os.path.exists(f) else None


def best_val(run):
    f = os.path.join(R, run, "history.json")
    if not os.path.exists(f):
        return np.nan, np.nan, np.nan
    h = json.load(open(f))
    b = max(h, key=lambda r: r["val_iou_usable"])
    return b["val_iou_usable"], b["epoch"], len(h)


def main_row(run):
    m, m1 = load(run), load(run, "eval_test")
    if m is None:
        return None
    v, ep, n = best_val(run)
    p = m["pooled"]
    return dict(run=run, val_iou=v, best_ep=ep, epochs_run=n,
                test_iou=m1["pooled"]["iou_usable"] if m1 else np.nan, test_iou_tta=p["iou_usable"],
                ci_lo=m["ci95"]["iou_usable"][0] if isinstance(m.get("ci95"), dict) and "iou_usable" in m["ci95"] else np.nan,
                ci_hi=m["ci95"]["iou_usable"][1] if isinstance(m.get("ci95"), dict) and "iou_usable" in m["ci95"] else np.nan,
                P=p["precision_usable"], Rc=p["recall_usable"], F1=p["f1_usable"], mIoU=p["miou"], MCC=p["mcc"],
                MAPE=m["area"].get("mape_pct", np.nan) if isinstance(m.get("area"), dict) else np.nan,
                R2=m["area"].get("r2", np.nan) if isinstance(m.get("area"), dict) else np.nan)


def cv_images(prefix):
    dfs = []
    for k in range(5):
        f = os.path.join(R, prefix.format(k=k), ev, "per_image.csv")
        if not os.path.exists(f):
            return None
        d = pd.read_csv(f)
        d["fold"] = k
        dfs.append(d)
    d = pd.concat(dfs, ignore_index=True)
    g, p, i = d.gt_usable_px, d.pred_usable_px, d.iou_usable
    d["inter"] = i * (g + p) / (1 + i)
    d["union"] = g + p - d["inter"]
    return d


def cv_summary(prefix):
    d = cv_images(prefix)
    if d is None:
        return None, None
    folds = [load(prefix.format(k=k))["pooled"]["iou_usable"] for k in range(5)]
    pooled = d.inter.sum() / d.union.sum()
    return dict(setting=prefix.replace("_cv{k}_", " ").replace("{k}", ""), n_images=len(d),
                fold_mean=np.mean(folds), fold_sd=np.std(folds, ddof=1), fold_min=min(folds), fold_max=max(folds),
                pooled_iou=pooled, per_image_mean=d.iou_usable.mean()), (d, folds)


def paired(a, b, name):
    (da, fa), (db, fb) = a, b
    m = da.merge(db, on="image", suffixes=("_a", "_b"))
    diff = m.iou_usable_a - m.iou_usable_b
    w = wilcoxon(m.iou_usable_a, m.iou_usable_b)
    # bootstrap CI of pooled-IoU difference over images
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(m), (2000, len(m)))
    ia, ua, ib, ub = (m[c].to_numpy() for c in ("inter_a", "union_a", "inter_b", "union_b"))
    bd = ia[idx].sum(1) / ua[idx].sum(1) - ib[idx].sum(1) / ub[idx].sum(1)
    return dict(comparison=name, n=len(m), pooled_diff=ia.sum() / ua.sum() - ib.sum() / ub.sum(),
                ci95=(np.percentile(bd, 2.5), np.percentile(bd, 97.5)),
                median_img_diff=diff.median(), a_better=int((diff > 0).sum()), b_better=int((diff < 0).sum()),
                wilcoxon_p=w.pvalue, folds_a_better=int(sum(x > y for x, y in zip(fa, fb))))


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.precision", 4)
    runs = sorted(r for r in os.listdir(R) if os.path.isdir(os.path.join(R, r)) and ("_main_" in r or r.startswith("p")))
    rows = [x for x in (main_row(r) for r in runs) if x]
    print(f"== Main split test ({ev}) ==")
    print(pd.DataFrame(rows).to_string(index=False))

    cv = {}
    for pre in ("mc_cv{k}_msroofnet", "mc_cv{k}_unet", "sc_cv{k}_msroofnet", "sc_cv{k}_unet", "in_cv{k}_msroofnet",
                "ftA_cv{k}_msroofnet", "ftE_cv{k}_msroofnet", "rA_cv{k}_msroofnet", "rE_cv{k}_msroofnet", "sA_cv{k}_msroofnet"):
        s, raw = cv_summary(pre)
        if s:
            cv[pre] = raw
            print(s) if False else None
            cv.setdefault("_rows", []).append(s)
    print(f"\n== Grouped 5-fold CV ({ev}) ==")
    print(pd.DataFrame(cv.get("_rows", [])).to_string(index=False))

    print("\n== Paired comparisons (a minus b) ==")
    out = []
    for a, b, n in (("mc_cv{k}_msroofnet", "sc_cv{k}_msroofnet", "multi vs single context (MSRoofNet)"),
                    ("mc_cv{k}_unet", "sc_cv{k}_unet", "multi vs single context (U-Net)"),
                    ("mc_cv{k}_msroofnet", "in_cv{k}_msroofnet", "multi-context vs ImageNet only (MSRoofNet)"),
                    ("sc_cv{k}_msroofnet", "in_cv{k}_msroofnet", "single-context vs ImageNet only (MSRoofNet)"),
                    ("ftA_cv{k}_msroofnet", "mc_cv{k}_msroofnet", "A frozen encoder vs C (MSRoofNet)"),
                    ("ftE_cv{k}_msroofnet", "mc_cv{k}_msroofnet", "E same LR vs C (MSRoofNet)"),
                    ("ftA_cv{k}_msroofnet", "in_cv{k}_msroofnet", "A frozen encoder vs ImageNet only"),
                    ("rA_cv{k}_msroofnet", "ftA_cv{k}_msroofnet", "A: with RID usable stage vs without"),
                    ("rE_cv{k}_msroofnet", "ftE_cv{k}_msroofnet", "E: with RID usable stage vs without"),
                    ("rA_cv{k}_msroofnet", "in_cv{k}_msroofnet", "A with RID stage vs ImageNet only"),
                    ("sA_cv{k}_msroofnet", "ftA_cv{k}_msroofnet", "A: AIRS only vs 4 roof datasets"),
                    ("sA_cv{k}_msroofnet", "in_cv{k}_msroofnet", "A: AIRS only vs ImageNet only"),
                    ("mc_cv{k}_msroofnet", "mc_cv{k}_unet", "MSRoofNet vs U-Net (multi)"),
                    ("sc_cv{k}_msroofnet", "sc_cv{k}_unet", "MSRoofNet vs U-Net (single)")):
        if a in cv and b in cv:
            out.append(paired(cv[a], cv[b], n))
    print(pd.DataFrame(out).to_string(index=False))


# ==================================================================================================
# PART 14 / 22 · COMMANDS: Stage 1 multi-context pretraining (PowerShell, shown as comments)
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\run_multi.ps1
# ==================================================================================================

# # Multi-context pretraining -> Dhaka fine-tuning, then a same-budget single-context
# # control, then grouped 5-fold CV for every configuration.
# $ErrorActionPreference = "Continue"
# $env:PYTHONWARNINGS = "ignore"
# Set-Location $PSScriptRoot
# $py = "C:\Rifat\Anaconda\envs\Gis_CV\python.exe"
# $variants = @("msroofnet", "unet")
#
# function Finetune($init, $tag, $v, $split) {
#     $out = "runs/${tag}_${split}_$v"
#     if (Test-Path "$out/eval_test_tta/metrics.json") { return }
#     & $py train.py --data dhaka --variant $v --split $split --init $init --epochs 60 --patience 12 --lr 1e-4 --out $out *> "$out.log"
#     & $py evaluate.py --ckpt "$out/best.pt" --split $split *> "${out}_eval.log"
#     & $py evaluate.py --ckpt "$out/best.pt" --split $split --tta --save-masks *> "${out}_eval_tta.log"
# }
#
# # 0. wait until Open Cities is converted
# while (-not (Test-Path data/ext/opencities/index.json)) { Start-Sleep -Seconds 60 }
#
# # 1. Stage 1, multi-context roof pretraining (Christchurch + East Asia + worldwide + Africa)
# foreach ($v in $variants) {
#     if (-not (Test-Path "runs/m1_$v/best.pt")) {
#         & $py train.py --data multi --sources airs,bonai,whu_sat1,opencities --variant $v --epochs 40 --samples 4000 --patience 10 --out "runs/m1_$v" *> "runs/m1_$v.log"
#     }
#     Finetune "runs/m1_$v/best.pt" "mc" $v "main"
# }
#
# # 2. Same-budget single-context control (Christchurch only), for a fair ablation
# foreach ($v in $variants) {
#     if (-not (Test-Path "runs/s1_$v/best.pt")) {
#         & $py train.py --data airs --variant $v --epochs 40 --samples 4000 --patience 10 --out "runs/s1_$v" *> "runs/s1_$v.log"
#     }
#     Finetune "runs/s1_$v/best.pt" "sc" $v "main"
# }
#
# # 3. Grouped 5-fold CV for all four configurations
# foreach ($k in 0..4) {
#     foreach ($v in $variants) {
#         Finetune "runs/m1_$v/best.pt" "mc" $v "cv$k"
#         Finetune "runs/s1_$v/best.pt" "sc" $v "cv$k"
#     }
# }
# "done" | Out-File runs/multi_done.txt


# ==================================================================================================
# PART 15 / 22 · COMMANDS: final model hA, CV and main split (PowerShell, shown as comments)
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\run_height.ps1
# ==================================================================================================

# # Model A + height branch (hA): same recipe as the RGB model A on the 207 images (4-dataset encoder m1,
# # frozen, lr 1e-4), plus --height (relative height + slope from Depth Anything V2 Small via data/height).
# # The RGB model is kept untouched: runs/xA_cv*, runs/A207_main_msroofnet, and a full backup in
# # C:\Rifat\geoAI\revision_2\ms_roofseg_backup_RGB_modelA_2026-12-18
# $ErrorActionPreference = "Continue"
# $env:PYTHONWARNINGS = "ignore"
# Set-Location $PSScriptRoot
# $py = "C:\Rifat\Anaconda\envs\Gis_CV\python.exe"
# Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
# [W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
#
# $common = @("--data", "dhaka", "--variant", "msroofnet", "--init", "runs/m1_msroofnet/best.pt",
#             "--epochs", "60", "--patience", "12", "--lr", "1e-4", "--freeze-encoder", "--height")
# # 1. 5-fold CV on the 207 images
# foreach ($k in 0..4) {
#     $out = "runs/hA_cv${k}_msroofnet"
#     if (-not (Test-Path "$out/best.pt")) { & $py train.py @common --split "cv${k}_207" --out $out *> "$out.log" }
#     foreach ($s in @("0.75", "0.5")) {
#         if (Test-Path "$out/eval_test_s$s/metrics.json") { continue }
#         & $py evaluate.py --ckpt "$out/best.pt" --split "cv${k}_207" --scales $s --boot 200 *> "runs/zoomcv_hA_cv${k}_$s.log"
#     }
# }
# & $py compare_height.py --scale 0.75 *> runs/summary_height_s0.75.txt
# & $py compare_height.py --scale 0.5 --no-zones *> runs/summary_height_s0.5.txt
#
# # 2. main 80/10/10 split (165/21/21): scale chosen on val, then test
# $out = "runs/hA207_main_msroofnet"
# if (-not (Test-Path "$out/best.pt")) { & $py train.py @common --split main_207 --out $out *> "$out.log" }
# foreach ($s in @("0.5", "0.75", "1.0")) {
#     & $py evaluate.py --ckpt "$out/best.pt" --set val --split main_207 --scales $s --boot 200 *> "runs/zoomval_hA207_$s.log"
#     & $py evaluate.py --ckpt "$out/best.pt" --split main_207 --scales $s --boot 1000 --tag "eval_test207_s$s" *> "${out}_test207_$s.log"
# }
# [W.P]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
# "done" | Out-File runs/height_done.txt


# ==================================================================================================
# PART 16 / 22 · Predict a folder of new screenshots with hA
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\predict_folder.py
# ==================================================================================================

"""Run the final model (RGB + height, hA) on every screenshot in a folder.

    python predict_folder.py --images <folder> --out <folder> [--eye-alt-csv alts.csv]

Per image: photo | usable-roof overlay | height map strip, binary mask, and a CSV row with the usable share.
If a CSV with columns image,eye_alt[,ground_elev] is given, area (m2) and energy are added, with
GSD = 2 * (eye_alt - ground_elev) * tan(FOV/2) / image width (FOV assumed 60 deg, to be calibrated).
"""
import argparse
import csv
import glob
import math
import os

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from depth_check import MODEL_ID, depth_map, slope_map
from engine import predict_full
from height_filter import filter_mask
from make_figures import fit_width, label, tint
from model import load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default="runs/hA207_main_msroofnet/best.pt")
    p.add_argument("--scale", type=float, default=0.75)
    p.add_argument("--eye-alt-csv", default=None)
    p.add_argument("--fov-deg", type=float, default=60.0)
    p.add_argument("--irradiance", type=float, default=4.5)
    p.add_argument("--efficiency", type=float, default=0.18)
    p.add_argument("--pr", type=float, default=1.0)
    p.add_argument("--height-filter", type=float, default=0.0,
                   help="cities outside Dhaka only: drop predicted patches whose median relative height is "
                        "below this (0.15 recommended; 0 = off, the validated Dhaka pipeline)")
    a = p.parse_args()

    alts = {}
    if a.eye_alt_csv:
        for r in csv.DictReader(open(a.eye_alt_csv)):
            alts[os.path.splitext(r["image"])[0]] = (float(r["eye_alt"]), float(r.get("ground_elev") or 0))

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    dnet = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).cuda().eval()
    model, ck = load_checkpoint(a.ckpt)
    crop = ck["args"]["crop"]
    use_h = ck["args"].get("height", False)

    os.makedirs(a.out, exist_ok=True)
    files = sorted(f for e in ("png", "jpg", "jpeg") for f in glob.glob(os.path.join(a.images, f"*.{e}")))
    rows = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        h = depth_map(proc, dnet, img)
        s = slope_map(h)
        x = np.concatenate([img, (np.stack([h, s], -1) * 255).round().astype(np.uint8)], -1) if use_h else img
        m = predict_full(model, x, (a.scale,), False, window=crop, stride=crop * 2 // 3) > 0.5
        r = {"image": name, "width": img.shape[1], "height": img.shape[0]}
        if a.height_filter > 0:
            r["usable_pct_before_filter"] = round(100 * m.mean(), 2)
            m = filter_mask(m, h, a.height_filter)
        r["usable_pct"] = round(100 * m.mean(), 2)
        if name in alts:
            ea, ge = alts[name]
            gsd = 2 * (ea - ge) * math.tan(math.radians(a.fov_deg) / 2) / img.shape[1]
            area = m.sum() * gsd ** 2
            r |= {"eye_alt": ea, "gsd_m": round(gsd, 4), "area_m2": round(area, 1),
                  "kwh_day": round(area * a.irradiance * a.efficiency * a.pr, 1)}
        rows.append(r)
        cv2.imwrite(os.path.join(a.out, f"{name}_mask.png"), (m * 255).astype(np.uint8))
        W = 640
        hv = cv2.cvtColor(cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        ov = tint(img, m, np.array([255, 215, 0]), 0.55)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, (230, 40, 40), max(1, img.shape[1] // 600))
        cap = f"usable {r['usable_pct']}%" + (f" (height filter {a.height_filter})" if a.height_filter > 0 else "") + (f" | {r['area_m2']:,.0f} m2" if "area_m2" in r else "")
        panels = [label(fit_width(img, W), name), label(fit_width(ov, W), cap), label(fit_width(hv, W), "height")]
        sep = np.full((panels[0].shape[0], 6, 3), 255, np.uint8)
        st = np.hstack([panels[0], sep, panels[1], sep, panels[2]])
        cv2.imwrite(os.path.join(a.out, f"{name}_result.jpg"), cv2.cvtColor(st, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(r, flush=True)
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as fh:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("saved to", os.path.abspath(a.out))


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 17 / 22 · Height post-filter (tune and CV)
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\height_filter.py
# ==================================================================================================

"""Post-filter: drop predicted usable-roof patches that sit on low ground according to the relative height map.

A connected patch of the predicted mask is removed when its median relative height (0-1 within the image,
data/height or computed on the fly) is below --thr. Whole patches are judged, not single pixels, so a roof
whose height varies across it is not cut apart.

    python height_filter.py tune      # choose the threshold on the 21 validation images (main_207, model hA207)
    python height_filter.py cv --thr T  # effect on the 5-fold CV test images (207), model hA_cv*
"""
import argparse

import cv2
import numpy as np
import torch

from datasets import dhaka_split, load_dhaka
from engine import counts, metrics_from_counts, predict_full
from model import load_checkpoint

THRS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35)


def filter_mask(mask, height, thr, min_px=0):
    """mask bool HxW, height float 0-1 HxW -> mask without low patches."""
    if thr <= 0:
        return mask
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    out = mask.copy()
    for i in range(1, n):
        c = lab == i
        if np.median(height[c]) < thr or c.sum() < min_px:
            out[c] = False
    return out


@torch.no_grad()
def predictions(ckpt, names, scale=0.75):
    model, ck = load_checkpoint(ckpt)
    crop = ck["args"]["crop"]
    out = []
    for n, img5, lab in load_dhaka(names, True):
        p = predict_full(model, img5, (scale,), False, window=crop, stride=crop * 2 // 3) > 0.5
        out.append((n, p, lab, img5[..., 3] / 255.0))
    return out


def score(preds, thr):
    tp = fp = fn = tn = 0
    low_fp = 0
    for _, p, lab, h in preds:
        q = filter_mask(p, h, thr)
        c = counts(q, lab)
        tp += c[0]; fp += c[1]; fn += c[2]; tn += c[3]
        low_fp += int((q & (lab == 0) & (h < 0.35)).sum())
    m = metrics_from_counts(tp, fp, fn, tn)
    return m["iou_usable"], m["precision_usable"], m["recall_usable"], 100 * low_fp / max(tp + fp, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "cv"])
    ap.add_argument("--thr", type=float, default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if a.mode == "tune":
        _, va, _ = dhaka_split("main_207")
        preds = predictions("runs/hA207_main_msroofnet/best.pt", va)
        print("validation (21 images), model hA207_main, scale 0.75")
        for t in THRS:
            iou, P, R, lf = score(preds, t)
            print(f"thr {t:.2f}: IoU {iou:.4f}  P {P:.3f}  R {R:.3f}  low-ground FP {lf:.2f}% of predicted")
    else:
        rows = {t: [] for t in (0.0, a.thr)}
        allp = []
        for k in range(5):
            _, _, te = dhaka_split(f"cv{k}_207")
            allp += predictions(f"runs/hA_cv{k}_msroofnet/best.pt", te)
        for t in (0.0, a.thr):
            iou, P, R, lf = score(allp, t)
            print(f"CV 207 images, thr {t:.2f}: pooled IoU {iou:.4f}  P {P:.3f}  R {R:.3f}  low-ground FP {lf:.2f}%")
        changed = []
        for n, p, lab, h in allp:
            q = filter_mask(p, h, a.thr)
            if (q != p).any():
                i0 = counts(p, lab); i1 = counts(q, lab)
                iou0 = i0[0] / max(i0[0] + i0[1] + i0[2], 1); iou1 = i1[0] / max(i1[0] + i1[1] + i1[2], 1)
                changed.append((n, round(iou0, 3), round(iou1, 3), int((p & ~q).sum())))
        changed.sort(key=lambda r: r[2] - r[1])
        print(f"images changed: {len(changed)}; worst 5:", changed[:5], "; best 5:", changed[-5:])


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 18 / 22 · Height post-filter on a folder (visual check)
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\height_filter_folder.py
# ==================================================================================================

"""Apply the height post-filter to saved hA predictions of a test folder (visual check only).

    python height_filter_folder.py --images <folder> --results <predict_folder output> [--thr 0.15 0.25]

Per image: hA prediction | filtered at each threshold, with the usable share, saved as
<results>/<name>_heightfilter.jpg. A predicted patch (8-connected) is dropped when its median relative
height is below the threshold (0.15 = value chosen on the Dhaka validation images).
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from depth_check import MODEL_ID, depth_map
from height_filter import filter_mask
from make_figures import fit_width, label, tint


def overlay(img, m):
    ov = tint(img, m, np.array([255, 215, 0]), 0.55)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cs, -1, (230, 40, 40), max(1, img.shape[1] // 600))
    return ov


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--thr", type=float, nargs="+", default=[0.15, 0.25])
    a = p.parse_args()
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    net = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).cuda().eval()
    for f in sorted(glob.glob(os.path.join(a.images, "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        mp = os.path.join(a.results, f"{name}_mask.png")
        if not os.path.exists(mp):
            continue
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
        with torch.no_grad():
            h = depth_map(proc, net, img)
        W = 640
        panels = [label(fit_width(overlay(img, m), W), f"{name}  hA  usable {100 * m.mean():.1f}%")]
        line = [f"{name}: hA {100 * m.mean():.1f}%"]
        for t in a.thr:
            q = filter_mask(m, h, t)
            panels.append(label(fit_width(overlay(img, q), W), f"height filter {t}  usable {100 * q.mean():.1f}%"))
            line.append(f"thr {t}: {100 * q.mean():.1f}%")
        sep = np.full((panels[0].shape[0], 6, 3), 255, np.uint8)
        st = panels[0]
        for pnl in panels[1:]:
            st = np.hstack([st, sep, pnl])
        cv2.imwrite(os.path.join(a.results, f"{name}_heightfilter.jpg"), cv2.cvtColor(st, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("  ".join(line))


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 19 / 22 · Labelling step 1: pre-label new images with hA
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\labeling\prelabel.py
# ==================================================================================================

"""Step 1 of model-assisted labelling: the final model hA pre-labels new screenshots.

    (Gis_CV) python labeling/prelabel.py --images <folder with new screenshots> --out <project folder>

Writes into <project folder>:
  images/<name>.png        copy of each screenshot (Label Studio serves these)
  prelabels/<name>.png     hA usable-roof mask, 0 / 255, same format as the training masks
  overlays/<name>.jpg      screenshot with the prediction in yellow, for a quick look
  review.csv               per image: size, usable %, uncertain %, group
Groups: 'test' = held out and labelled from scratch (no pre-label is shown), then
'quick' / 'fix' / 'careful' = the rest split into thirds by uncertainty (share of pixels with
probability between 0.3 and 0.7). Re-running keeps earlier groups and only adds new images.
"""
import argparse
import csv
import glob
import os
import shutil
import sys

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depth_check import MODEL_ID, depth_map, slope_map  # noqa: E402
from engine import predict_full  # noqa: E402
from model import load_checkpoint  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "hA207_main_msroofnet", "best.pt"))
    p.add_argument("--scale", type=float, default=0.75)
    p.add_argument("--test-frac", type=float, default=0.15, help="share held out as a from-scratch test set")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    for d in ("images", "prelabels", "overlays"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    review_path = os.path.join(a.out, "review.csv")
    old = {r["image"]: r for r in csv.DictReader(open(review_path))} if os.path.exists(review_path) else {}

    files = sorted(f for e in ("png", "jpg", "jpeg") for f in glob.glob(os.path.join(a.images, f"*.{e}")))
    new = [f for f in files if os.path.splitext(os.path.basename(f))[0] not in old]
    print(f"{len(files)} images found, {len(new)} new")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    dnet = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).cuda().eval()
    model, ck = load_checkpoint(a.ckpt)
    crop = ck["args"]["crop"]

    rows = dict(old)
    for i, f in enumerate(new):
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f)
        if img is None:
            print("  cannot read", f); continue
        cv2.imwrite(os.path.join(a.out, "images", f"{name}.png"), img)  # always PNG, lossless
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h = depth_map(proc, dnet, rgb)
        s = slope_map(h)
        x = np.concatenate([rgb, (np.stack([h, s], -1) * 255).round().astype(np.uint8)], -1)
        prob = predict_full(model, x, (a.scale,), False, window=crop, stride=crop * 2 // 3)
        m = prob > 0.5
        cv2.imwrite(os.path.join(a.out, "prelabels", f"{name}.png"), (m * 255).astype(np.uint8))
        ov = rgb.copy()
        ov[m] = (0.55 * ov[m] + 0.45 * np.array([255, 215, 0])).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, (230, 40, 40), max(1, rgb.shape[1] // 600))
        cv2.imwrite(os.path.join(a.out, "overlays", f"{name}.jpg"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows[name] = {"image": name, "width": rgb.shape[1], "height": rgb.shape[0],
                      "usable_pct": round(100 * m.mean(), 2),
                      "uncertain_pct": round(100 * ((prob > 0.3) & (prob < 0.7)).mean(), 2), "group": ""}
        print(f"  [{i + 1}/{len(new)}] {name}  usable {rows[name]['usable_pct']}%  "
              f"uncertain {rows[name]['uncertain_pct']}%", flush=True)

    # groups: keep earlier test choices; hold out test-frac of the new images; rank the rest by uncertainty
    new_names = [os.path.splitext(os.path.basename(f))[0] for f in new
                 if os.path.splitext(os.path.basename(f))[0] in rows]
    rng = np.random.default_rng(a.seed + len(old))
    n_test = int(round(a.test_frac * len(new_names)))
    for n in rng.choice(new_names, n_test, replace=False) if n_test else []:
        rows[n]["group"] = "test"
    rest = sorted((r for r in rows.values() if r["group"] != "test"), key=lambda r: float(r["uncertain_pct"]))
    for i, r in enumerate(rest):
        r["group"] = ("quick", "fix", "careful")[min(2, 3 * i // max(1, len(rest)))]

    with open(review_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "width", "height", "usable_pct", "uncertain_pct", "group"])
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (("test", "careful", "fix", "quick").index(r["group"]),
                                                         -float(r["uncertain_pct"]))))
    counts = {g: sum(r["group"] == g for r in rows.values()) for g in ("test", "quick", "fix", "careful")}
    print("groups:", counts)
    print("next: (labelstudio env) python labeling/make_ls_tasks.py --project", os.path.abspath(a.out))


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 20 / 22 · Labelling step 2: Label Studio tasks
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\labeling\make_ls_tasks.py
# ==================================================================================================

"""Step 2: turn the hA pre-labels into a Label Studio import file (brush pre-annotations).

    (labelstudio env) python labeling/make_ls_tasks.py --project <project folder>

Writes <project folder>/tasks.json and label_config.xml. Each task points to images/<name>.png through
Label Studio's local-file serving (start it with start_labelstudio.ps1). Test images get no pre-label.
Tasks are ordered test first, then careful, fix, quick, so the hardest work comes while you are fresh.
"""
import argparse
import csv
import json
import os

import cv2
from label_studio_sdk.converter.brush import mask2rle

LABEL = "Usable"
CONFIG = f"""<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <BrushLabels name="label" toName="image">
    <Label value="{LABEL}" background="#FFD700"/>
  </BrushLabels>
</View>
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    a = p.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.project, "review.csv"))))
    tasks = []
    for r in rows:
        name = r["image"]
        task = {"data": {"image": f"/data/local-files/?d=images/{name}.png", "name": name,
                         "group": r["group"], "uncertain_pct": float(r["uncertain_pct"])}}
        if r["group"] != "test":
            m = cv2.imread(os.path.join(a.project, "prelabels", f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            res = []
            if m is not None and m.any():
                res = [{"from_name": "label", "to_name": "image", "type": "brushlabels",
                        "original_width": m.shape[1], "original_height": m.shape[0], "image_rotation": 0,
                        "value": {"format": "rle", "rle": mask2rle((m > 127).astype("uint8") * 255),
                                  "brushlabels": [LABEL]}}]
            task["predictions"] = [{"model_version": "hA_scale0.75", "result": res}]
        tasks.append(task)
    with open(os.path.join(a.project, "tasks.json"), "w") as f:
        json.dump(tasks, f)
    with open(os.path.join(a.project, "label_config.xml"), "w") as f:
        f.write(CONFIG)
    print(f"{len(tasks)} tasks ({sum('predictions' in t for t in tasks)} with pre-labels) -> "
          f"{os.path.join(a.project, 'tasks.json')}")


if __name__ == "__main__":
    main()


# ==================================================================================================
# PART 21 / 22 · Labelling step 3: start Label Studio (PowerShell, shown as comments)
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\labeling\start_labelstudio.ps1
# ==================================================================================================

# # Start Label Studio so it can show the images of a labelling project folder.
# #   .\labeling\start_labelstudio.ps1 -Project C:\Rifat\geoAI\revision_2\new_labels
# # Then open http://localhost:8080 in the browser.
# param([string]$Project = "C:\Rifat\geoAI\revision_2\new_labels")
# $env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
# $env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = (Resolve-Path $Project).Path
# & C:\Rifat\Anaconda\envs\labelstudio\Scripts\label-studio.exe start --port 8080


# ==================================================================================================
# PART 22 / 22 · Labelling step 4: export corrected labels to masks
# Source: C:\Rifat\geoAI\revision_2\ms_roofseg\labeling\export_to_masks.py
# ==================================================================================================

"""Step 4: turn a Label Studio JSON export of your corrected labels back into training masks.

    (labelstudio env) python labeling/export_to_masks.py --project <project folder> --export <export.json>

Writes <project folder>/masks/<name>.png (0 / 255, same format as the training masks) for every task
that has a submitted annotation, and reports how much each corrected mask differs from the hA
pre-label (changed % of pixels), so you can spot images accepted without a real check.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from label_studio_sdk.converter.brush import decode_rle


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--export", required=True, help="Label Studio export, format JSON")
    a = p.parse_args()
    os.makedirs(os.path.join(a.project, "masks"), exist_ok=True)
    tasks = json.load(open(a.export, encoding="utf-8"))
    out = []
    for t in tasks:
        name = t["data"].get("name") or os.path.splitext(os.path.basename(t["data"]["image"]))[0]
        anns = [x for x in t.get("annotations", []) if not x.get("was_cancelled")]
        if not anns:
            continue
        ann = max(anns, key=lambda x: x.get("updated_at") or x.get("created_at") or "")
        img = cv2.imread(os.path.join(a.project, "images", f"{name}.png"))
        H, W = img.shape[:2]
        m = np.zeros((H, W), bool)
        for r in ann["result"]:
            if r.get("type") != "brushlabels" or r["value"].get("format") != "rle":
                continue
            h, w = r["original_height"], r["original_width"]
            layer = decode_rle(r["value"]["rle"]).reshape(h, w, 4)[:, :, 3] > 127
            if (h, w) != (H, W):
                layer = cv2.resize(layer.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            m |= layer
        cv2.imwrite(os.path.join(a.project, "masks", f"{name}.png"), (m * 255).astype(np.uint8))
        pre = cv2.imread(os.path.join(a.project, "prelabels", f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        changed = round(100 * ((pre > 127) != m).mean(), 2) if pre is not None else None
        out.append({"image": name, "group": t["data"].get("group", ""), "usable_pct": round(100 * m.mean(), 2),
                    "changed_vs_prelabel_pct": changed})
    with open(os.path.join(a.project, "masks_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "group", "usable_pct", "changed_vs_prelabel_pct"])
        w.writeheader(); w.writerows(out)
    untouched = [r["image"] for r in out if r["group"] != "test" and r["changed_vs_prelabel_pct"] == 0]
    print(f"{len(out)} masks written to {os.path.join(a.project, 'masks')}")
    if untouched:
        print(f"{len(untouched)} pre-labels accepted with no change (check these were really reviewed):",
              ", ".join(untouched[:20]))


if __name__ == "__main__":
    main()


# ==================================================================================================
# END
# ==================================================================================================
