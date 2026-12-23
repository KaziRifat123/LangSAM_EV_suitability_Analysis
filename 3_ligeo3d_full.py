r"""
LiGeo3D (Urban3R): CLASSIFIED 3D STREET POINT CLOUDS FROM PHOTOS, WITH THE HIDDEN FACADE FILLED:
THE WHOLE PROJECT, START TO END

A reading copy: each PART below is the exact, unchanged contents of the file named in its banner,
in the order the pipeline runs. The project itself is the package c:\Users\krh0381\dust3r\urban3r,
whose modules import each other (`from urban3r.semantics import ...`), so RUN it from the repo root:
    python -m urban3r.classify --fill-facade

Pipeline
  PART 1  semantics.py    per-pixel class probabilities: SegFormer-B5 (Cityscapes) + Grounding DINO + SAM2
  PART 2  reconstruct.py  MUSt3R pointmaps for all views in one world frame (the file also keeps the
                          older DUSt3R backend; the study uses MUSt3R, the default)
  PART 3  classify.py     labels onto the 3D grid, fusion across views (KD-tree, tol 2% of depth),
                          confident points kept, LAS/PLY export; --fill-facade calls PART 4 and 5
  PART 4  facade_fill.py  fitted pinhole cameras, RANSAC wall plane, straight-on wall texture, LaMa
                          inpainting, tree-free photos, facade points on the plane
  PART 5  final_cloud.py  MUSt3R on the tree-free photos, Umeyama similarity (trimmed, 1/depth^2),
                          final cloud with a source flag (0 observed, 1 real colour, 2 inpainted)
  Next    LiDAR registration (ICP with a similarity, which also gives metres): not built yet.

Not included: classify_v1_dust3r.py and compare.py (the DUSt3R comparison).

Practice lessons: interview_prep/lessons/C1-C4.
"""


# ==================================================================================================
# PART 1 / 5 · Semantic labels for each photo
# Source: c:\Users\krh0381\dust3r\urban3r\semantics.py
# ==================================================================================================

"""
Per-pixel class probabilities for a street photo.

Labels are computed once per photo, on the original image, so they do not
depend on the 3D model. DUSt3R and MUSt3R crop and resize photos differently;
each pipeline maps these probabilities onto its own pixel grid with to_grid().

Sources
  1. SegFormer-B5 trained on Cityscapes gives a class distribution for every
     pixel (road, sidewalk, terrain, building, vegetation, sky, cars, ...).
     It runs at two scales, each also mirrored, and the four results are
     averaged. Cityscapes labels a whole tree (trunk, branches and leaves) as
     vegetation, which is the class definition we want.
  2. Grounding DINO + SAM2 add open-vocabulary instance masks:
       - DROP_PROMPT objects (cars, people, signs, ...) are removed outright,
         even where SegFormer missed them.
       - TREE_PROMPT masks mark whole trees. Inside one, the odds of
         vegetation are multiplied by TREE_PRIOR, so a trunk that SegFormer
         half-confused with a pole still ends up as vegetation.
  3. Crown refinement (sky_in_crowns). Cityscapes annotators drew trees as
     filled outlines, so SegFormer calls everything inside a bare crown
     vegetation, including the sky seen between branches. A colour model of
     this photo's sky, learned from pixels SegFormer is sure are sky, takes
     those gaps back. Known gap: the facade seen between bare branches still
     comes out as vegetation (see sky_in_crowns for why colour can't fix it).

Classes (CLASS_NAMES): 0 unlabeled (sky, objects, anything else, removed),
1 road (road, sidewalk, grass), 2 building, 3 vegetation (whole trees, bushes).
"""
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from PIL.ImageOps import exif_transpose
from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                          Sam2Model, Sam2Processor, SegformerForSemanticSegmentation,
                          SegformerImageProcessor)

SEGFORMER_ID = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
GDINO_ID = "IDEA-Research/grounding-dino-base"   # finds more, and tighter, boxes than tiny
SAM2_ID = "facebook/sam2.1-hiera-large"

CLASS_NAMES = {0: "unlabeled", 1: "road", 2: "building", 3: "vegetation"}
CLASS_IDS = {name: cid for cid, name in CLASS_NAMES.items()}

# Cityscapes class -> our class. Classes not listed here (sky, fence, pole,
# traffic light, traffic sign, person, rider and every vehicle) go to 0.
CITYSCAPES_TO_CLASS = {
    "road": 1, "sidewalk": 1,
    "terrain": 1,         # grass and bare soil: merged into road, as before
    "building": 2, "wall": 2,
    "vegetation": 3,      # trees (trunk, branches, leaves), hedges, bushes
}

DROP_PROMPT = "car . truck . bus . van . person . bicycle . motorcycle . traffic sign ."
DROP_MAX_AREA = 0.25   # a drop box covering more of the photo than this is a false hit
TREE_PROMPT = "tree ."
TREE_PRIOR = 2.0       # inside a tree mask, vegetation odds x2

REFINE_CROWNS = True   # False: keep the sky inside SegFormer's crowns (for an ablation)
COLOUR_DIST = 3.0      # Mahalanobis distance in Lab: ~99th percentile of sky's own pixels

SEG_LONG_SIDES = (1024, 1536)   # SegFormer scales (long side, px), averaged
LABEL_MAX_SIDE = 1536           # labels are computed at most at this size

# Speed: fp16 for the labelling networks on the GPU (softmax stays in fp32)
USE_FP16 = True

# Bright colours, so every class is easy to see on photos and in 3D
CLASS_COLORS = np.array([
    [0.00, 0.00, 0.00],  # 0 unlabeled
    [0.00, 0.31, 1.00],  # 1 road        blue (includes sidewalk, grass and lawn)
    [1.00, 0.00, 1.00],  # 2 building    magenta
    [0.00, 1.00, 0.00],  # 3 vegetation  green (whole trees)
])

_NET = {}   # models are loaded once and kept, so re-running is fast


def load_labelers(device):
    if "segformer" not in _NET:
        print(f"      Loading {SEGFORMER_ID} ...")
        _NET["segformer"] = (SegformerImageProcessor.from_pretrained(SEGFORMER_ID),
                             SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_ID).eval())
        print(f"      Loading {GDINO_ID} ...")
        _NET["gdino"] = (AutoProcessor.from_pretrained(GDINO_ID),
                         AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).eval())
        print(f"      Loading {SAM2_ID} ...")
        _NET["sam"] = (Sam2Processor.from_pretrained(SAM2_ID),
                       Sam2Model.from_pretrained(SAM2_ID).eval())
    for _, net in _NET.values():
        net.to(device)
    return _NET["segformer"], _NET["gdino"], _NET["sam"]


def release_labelers():
    """Move the labelling networks to the CPU, leaving the GPU to the 3D model.

    With a 3D model's weights on the GPU as well, the labelling networks ran
    about 30x slower on this machine (and the reverse is likely too).
    """
    for _, net in _NET.values():
        net.to("cpu")
    torch.cuda.empty_cache()


# =========================================================================
# SegFormer: dense class distribution
# =========================================================================
@torch.no_grad()
def segformer_probs(img, device):
    """img: HxWx3 uint8. Returns 19xHxW Cityscapes class probabilities (on device)."""
    (proc, seg), _, _ = load_labelers(device)
    H, W = img.shape[:2]
    mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)
    x = (torch.from_numpy(img).to(device).permute(2, 0, 1)[None].float() / 255 - mean) / std
    amp = torch.autocast(device_type="cuda", dtype=torch.float16,
                         enabled=USE_FP16 and device == "cuda")

    probs = torch.zeros(1, seg.config.num_labels, H, W, device=device)
    for side in SEG_LONG_SIDES:
        s = side / max(H, W)
        size = (round(H * s / 32) * 32, round(W * s / 32) * 32)
        xs = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
        for flip in (False, True):
            with amp:
                logits = seg(pixel_values=xs.flip(-1) if flip else xs).logits.float()
            if flip:
                logits = logits.flip(-1)
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
            probs += logits.softmax(dim=1)
    return probs[0] / (2 * len(SEG_LONG_SIDES))


# =========================================================================
# Grounding DINO + SAM2: instance masks for a text prompt
# =========================================================================
@torch.no_grad()
def prompt_mask(pil, prompt, embeddings, device, box_thr=0.3, text_thr=0.25, max_area=1.0):
    """Union of the SAM2 masks of every Grounding DINO box for `prompt`. HxW bool."""
    return prompt_instances(pil, prompt, embeddings, device, box_thr, text_thr, max_area).any(dim=0)


@torch.no_grad()
def prompt_instances(pil, prompt, embeddings, device, box_thr=0.3, text_thr=0.25, max_area=1.0):
    """The SAM2 mask of every Grounding DINO box for `prompt`. N x H x W bool (CPU)."""
    _, (gproc, gdet), (sproc, sam) = load_labelers(device)
    W, H = pil.size
    inp = gproc(images=pil, text=prompt, return_tensors="pt").to(device)
    det = gproc.post_process_grounded_object_detection(
        gdet(**inp), inp.input_ids, threshold=box_thr, text_threshold=text_thr,
        target_sizes=[(H, W)])[0]
    boxes = det["boxes"].float().cpu().numpy()
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / (H * W)
    names = [n for n, ok in zip(det.get("text_labels", []), area <= max_area) if ok]
    boxes = boxes[area <= max_area]
    found = ", ".join(f"{k} x{v}" for k, v in Counter(names).items())
    print(f"        {prompt!r}: {len(boxes)} box(es) {found}")
    if len(boxes) == 0:
        return torch.zeros(0, H, W, dtype=torch.bool)

    s_inp = sproc(images=pil, input_boxes=[boxes.tolist()], return_tensors="pt")
    s_out = sam(image_embeddings=embeddings, input_boxes=s_inp["input_boxes"].to(device),
                multimask_output=False)
    masks = sproc.post_process_masks(s_out.pred_masks.float().cpu(), s_inp["original_sizes"])[0]
    return masks[:, 0].bool()


# =========================================================================
# Crown refinement: per-photo colour models
# =========================================================================
def colour_model(lab, k=3, n_max=20000):
    """k Gaussians (k-means clusters) fitted to Lab colour samples (N x 3)."""
    if len(lab) > n_max:
        lab = lab[np.random.default_rng(0).choice(len(lab), n_max, replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, assign, _ = cv2.kmeans(lab.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    model = []
    for c in range(k):
        x = lab[assign[:, 0] == c]
        if len(x) >= 50:
            model.append((x.mean(axis=0), np.linalg.inv(np.cov(x.T) + np.eye(3))))
    return model


def colour_dist(lab, model):
    """Mahalanobis distance of each Lab colour to the nearest Gaussian of `model`."""
    d = [np.einsum("ni,ij,nj->n", lab - m, P, lab - m) for m, P in model]
    return np.sqrt(np.min(d, axis=0))


def sky_in_crowns(img, cs, id2label, label, min_samples=500):
    """Find the sky-coloured pixels inside vegetation (gaps between branches).

    The sky colour model comes from pixels SegFormer is sure are sky
    (p > 0.95). The vegetation model comes from sure vegetation pixels that
    do not look like sky, since SegFormer is just as sure of the gaps inside
    a bare crown. A vegetation pixel is sky if its colour is within
    COLOUR_DIST of the sky model and closer to it than to vegetation.
    Returns an HxW bool mask.

    The same test does not work for the facade seen through branches: the
    facade pixels SegFormer is sure of are mostly beige stone and dark
    windows, and dark bark matches the windows better than brick does.
    """
    H, W = label.shape
    out = np.zeros(H * W, bool)
    idx = {name: int(i) for i, name in id2label.items()}
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    sure_sky = cs[idx["sky"]].reshape(-1) > 0.95
    v = np.flatnonzero(label.reshape(-1) == CLASS_IDS["vegetation"])
    if sure_sky.sum() < min_samples or len(v) == 0:
        return out.reshape(H, W)

    d_sky = colour_dist(lab[v], colour_model(lab[sure_sky]))
    pure = (cs[idx["vegetation"]].reshape(-1)[v] > 0.95) & (d_sky >= COLOUR_DIST)
    if pure.sum() < min_samples:
        return out.reshape(H, W)
    d_veg = colour_dist(lab[v], colour_model(lab[v][pure]))
    out[v[(d_sky < COLOUR_DIST) & (d_sky < d_veg)]] = True
    return out.reshape(H, W)


# =========================================================================
# All together
# =========================================================================
def labelling_photo(path):
    """The photo upright (as the 3D loaders see it), shrunk so its long side is
    at most LABEL_MAX_SIDE. Returns (PIL image, scale = labelling / photo size)."""
    pil = exif_transpose(Image.open(path)).convert("RGB")
    W0, H0 = pil.size
    scale = min(1.0, LABEL_MAX_SIDE / max(W0, H0))
    if scale < 1:
        pil = pil.resize((round(W0 * scale), round(H0 * scale)), Image.LANCZOS)
    return pil, scale


@torch.no_grad()
def tree_instances(path, device):
    """One mask per tree: Grounding DINO 'tree' boxes, each segmented by SAM2.

    The same detections as the tree prior in label_image(), kept apart, for
    facade_fill to remove a tree as a whole. Returns (N x H x W bool numpy
    at the labelling size, scale), like label_image().
    """
    pil, scale = labelling_photo(path)
    _, _, (sproc, sam) = load_labelers(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16,
                        enabled=USE_FP16 and device == "cuda"):
        pixel_values = sproc(images=pil, return_tensors="pt")["pixel_values"].to(device)
        embeddings = sam.get_image_embeddings(pixel_values)
        masks = prompt_instances(pil, TREE_PROMPT, embeddings, device)
    return masks.numpy(), scale


@torch.no_grad()
def label_image(path, device):
    """Class probabilities for one photo.

    Returns (prob, scale). prob is HxWxK float32 over CLASS_NAMES, at the
    labelling size (the photo, shrunk so its long side is at most
    LABEL_MAX_SIDE). scale = labelling size / photo size.
    """
    pil, scale = labelling_photo(path)
    img = np.array(pil)
    H, W = img.shape[:2]
    (_, seg), _, (sproc, sam) = load_labelers(device)

    # 1. SegFormer, summed into our classes
    cs = segformer_probs(img, device)
    prob = torch.zeros(len(CLASS_NAMES), H, W, device=device)
    for cs_id, name in seg.config.id2label.items():
        prob[CITYSCAPES_TO_CLASS.get(name, 0)] += cs[int(cs_id)]

    # 2. Instance masks. SAM2's image encoder is the slow part, so run it once
    #    and reuse the embedding for both prompts.
    amp = torch.autocast(device_type="cuda", dtype=torch.float16,
                         enabled=USE_FP16 and device == "cuda")
    with amp:
        pixel_values = sproc(images=pil, return_tensors="pt")["pixel_values"].to(device)
        embeddings = sam.get_image_embeddings(pixel_values)
        tree = prompt_mask(pil, TREE_PROMPT, embeddings, device).to(device)
        drop = prompt_mask(pil, DROP_PROMPT, embeddings, device, max_area=DROP_MAX_AREA).to(device)

    # A tree mask is a prior: P(veg | pixel) gets TREE_PRIOR times the odds
    veg = CLASS_IDS["vegetation"]
    prob[veg] = torch.where(tree, prob[veg] * TREE_PRIOR, prob[veg])
    prob /= prob.sum(dim=0, keepdim=True)
    prob = prob.permute(1, 2, 0).cpu().numpy()
    eye = np.eye(len(CLASS_NAMES), dtype=np.float32)

    # 3. Sky seen between the branches is sky, and is removed
    if REFINE_CROWNS:
        label = prob.argmax(axis=-1)
        gaps = sky_in_crowns(img, cs.cpu().numpy(), seg.config.id2label, label)
        prob[gaps] = eye[0]
        print(f"        crowns: {gaps.sum() / max((label == veg).sum(), 1):.1%} of vegetation is sky")

    # Objects to drop are removed outright (also when in front of a tree)
    prob[drop.cpu().numpy()] = eye[0]

    share = np.bincount(prob.argmax(axis=-1).flatten(), minlength=len(CLASS_NAMES))
    print("        argmax share: " + ", ".join(
        f"{CLASS_NAMES[c]} {100 * share[c] / share.sum():.0f}%" for c in CLASS_NAMES))
    return prob, scale


def to_grid(prob, scale, crop, hw):
    """Map a label_image() result onto a 3D model's pixel grid.

    crop: (x0, y0, x1, y1), the model's view of the photo in photo pixels.
    hw: the model's (H, W). Area averaging keeps the class mix inside each
    model pixel, so a pixel that straddles two classes gets a split vote.
    """
    x0, y0, x1, y1 = (int(round(v * scale)) for v in crop)
    H, W = hw
    patch = np.ascontiguousarray(prob[y0:y1, x0:x1])
    return cv2.resize(patch, (W, H), interpolation=cv2.INTER_AREA)


# ==================================================================================================
# PART 2 / 5 · 3D reconstruction (MUSt3R)
# Source: c:\Users\krh0381\dust3r\urban3r\reconstruct.py
# ==================================================================================================

"""
3D reconstruction backends. Both return a Recon: one pointmap per view, all in
one world frame, plus what the classifier needs (depth, confidence, crop).

  must3r  MUSt3R (CVPR 2025). The decoder keeps a memory of the views it has
          already seen and predicts every view's pointmap directly in the
          frame of the first view, in one pass. No pairwise inference and no
          global alignment, so the cost grows linearly with the view count.
  dust3r  DUSt3R. Inference on every ordered pair of views, then global
          alignment (gradient descent) to bring all pairs into one frame.

MUSt3R setup (once). Nothing is pip-installed: MUSt3R imports `dust3r` and
`croco`, and finds both in this repo.
  git clone https://github.com/naver/must3r C:\\Users\\krh0381\\must3r
  download https://download.europe.naverlabs.com/ComputerVision/MUSt3R/MUSt3R_512.pth
  into C:\\Users\\krh0381\\dust3r\\checkpoints (MD5 8854f948a8674fb1740258c1872f80dc)
"""
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from PIL.ImageOps import exif_transpose

DUST3R_REPO_PATH = r"C:\Users\krh0381\dust3r"
MUST3R_REPO_PATH = r"C:\Users\krh0381\must3r"
MUST3R_WEIGHTS = os.path.join(DUST3R_REPO_PATH, "checkpoints", "MUSt3R_512.pth")
DUST3R_ID = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"

# This repo goes first, so `import dust3r` finds it and not the empty
# submodule folder inside the MUSt3R clone.
for _p in (MUST3R_REPO_PATH, DUST3R_REPO_PATH):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from dust3r.cloud_opt import GlobalAlignerMode, global_aligner  # noqa: E402
from dust3r.image_pairs import make_pairs  # noqa: E402
from dust3r.inference import inference  # noqa: E402
from dust3r.model import AsymmetricCroCo3DStereo  # noqa: E402
from dust3r.utils.geometry import geotrf, inv  # noqa: E402
from dust3r.utils.image import ImgNorm, load_images  # noqa: E402

_NET = {}   # models are loaded once and kept, so re-running is fast


@dataclass
class Recon:
    backend: str
    imgs: list        # per view: HxWx3 float in [0, 1], the photo as the model saw it
    pts3d: list       # per view: HxWx3 float32, all views in one world frame
    depth: list       # per view: HxW float32, z in that view's own camera frame
    conf: list        # per view: HxW float32, confidence 1 + exp(x) (both models)
    crops: list       # per view: (x0, y0, x1, y1), the model's view in photo pixels
    cams2world: list  # per view: 4x4 float32
    seconds: float    # inference time, plus global alignment for DUSt3R


def reconstruct(backend, image_paths, device, image_size=512, **kw):
    if backend == "must3r":
        return reconstruct_must3r(image_paths, device, image_size, **kw)
    if backend == "dust3r":
        return reconstruct_dust3r(image_paths, device, image_size, **kw)
    raise ValueError(f"Unknown backend '{backend}' (use 'must3r' or 'dust3r')")


def _photo(path):
    """The photo upright, as DUSt3R's loader sees it (MUSt3R's ignores EXIF)."""
    return exif_transpose(Image.open(path)).convert("RGB")


# =========================================================================
# MUSt3R
# =========================================================================
@torch.no_grad()
def reconstruct_must3r(image_paths, device, image_size=512):
    from must3r.engine.inference import inference_multi_ar, postprocess
    from must3r.model import get_pointmaps_activation, load_model
    from must3r.tools.image import get_resize_function

    key = f"must3r_{image_size}"
    if key not in _NET:
        print(f"      Loading {MUST3R_WEIGHTS} ...")
        _NET[key] = load_model(MUST3R_WEIGHTS, device="cpu", img_size=image_size, verbose=False)
    encoder, decoder = (m.to(device) for m in _NET[key])

    # Same preprocessing as MUSt3R's demo: centre crop to the nearest training
    # aspect ratio (4:3, 16:9, ...), then resize to 512 px wide
    imgs, shapes, crops = [], [], []
    for path in image_paths:
        pil = _photo(path)
        W, H = pil.size
        resize, _, to_orig = get_resize_function(image_size, encoder.patch_size, H, W)
        img = resize(ImgNorm(pil))                       # 3xhxw in [-1, 1]
        h, w = img.shape[-2:]
        imgs.append(img.to(device))
        shapes.append(torch.tensor([h, w], dtype=torch.int32, device=device))
        x0, y0 = to_orig[0, 2], to_orig[1, 2]
        crops.append((x0, y0, x0 + to_orig[0, 0] * w, y0 + to_orig[1, 1] * h))

    # The first two views enter the memory together, then one view at a time
    # (as in MUSt3R's demo). The render pass then re-predicts every view
    # against the full memory, so view 0 also benefits from the later views.
    n = len(imgs)
    assert n >= 2, "MUSt3R needs at least two views"
    mem_batches = [2] + [1] * (n - 2)
    act = get_pointmaps_activation(decoder, verbose=False)

    t = time.perf_counter()
    _, out = inference_multi_ar(
        encoder, decoder, imgs, [torch.tensor(i) for i in range(n)], shapes, mem_batches,
        device=device, preserve_gpu_mem=True,
        post_process_function=lambda x: postprocess(x, pointmaps_activation=act, compute_cam=True))
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t

    # MUSt3R predicts the world-frame pointmap directly. Depth is its z in each
    # view's camera (pose from MUSt3R's own Procrustes fit), so depth and
    # pointmap describe exactly the same points.
    pts3d = [o["pts3d"].float() for o in out]
    c2w = [o["c2w"].float() for o in out]
    depth = [geotrf(inv(c), p)[..., 2] for c, p in zip(c2w, pts3d)]

    encoder.to("cpu")
    decoder.to("cpu")
    torch.cuda.empty_cache()
    return Recon(
        backend="must3r",
        imgs=[(im.permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5).clip(0, 1) for im in imgs],
        pts3d=[p.numpy() for p in pts3d],
        depth=[d.numpy() for d in depth],
        conf=[o["conf"].float().numpy() for o in out],
        crops=crops,
        cams2world=[c.numpy() for c in c2w],
        seconds=seconds)


# =========================================================================
# DUSt3R
# =========================================================================
def dust3r_crop(W1, H1, size=512, patch_size=16):
    """Where DUSt3R's load_images() crops a W1xH1 photo.

    It resizes the long side to `size`, then centre crops to a multiple of
    `patch_size` (dust3r/utils/image.py, load_images). Returns the crop box in
    photo pixels and the (H, W) of the cropped image.
    """
    S = max(W1, H1)
    W, H = (int(round(x * size / S)) for x in (W1, H1))
    cx, cy = W // 2, H // 2
    halfw = ((2 * cx) // patch_size) * patch_size / 2
    halfh = ((2 * cy) // patch_size) * patch_size / 2
    if W == H:
        halfh = 3 * halfw / 4
    sx, sy = W1 / W, H1 / H
    box = ((cx - halfw) * sx, (cy - halfh) * sy, (cx + halfw) * sx, (cy + halfh) * sy)
    return box, (int(2 * halfh), int(2 * halfw))


def reconstruct_dust3r(image_paths, device, image_size=512, niter=300, lr=0.01):
    assert image_size == 512, "dust3r_crop() follows the 512 loader only"
    if "dust3r" not in _NET:
        print(f"      Loading {DUST3R_ID} ...")
        _NET["dust3r"] = AsymmetricCroCo3DStereo.from_pretrained(DUST3R_ID).eval()
    model = _NET["dust3r"].to(device)

    t = time.perf_counter()
    images = load_images(image_paths, size=image_size, verbose=False)
    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
    with torch.no_grad():   # not inference_mode: the optimizer needs ordinary tensors
        output = inference(pairs, model, device, batch_size=1, verbose=False)
    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer)
    scene.compute_global_alignment(init="mst", niter=niter, schedule="cosine", lr=lr)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t

    with torch.no_grad():
        pts3d = [p.detach().cpu().numpy() for p in scene.get_pts3d()]
        depth = [d.detach().cpu().numpy() for d in scene.get_depthmaps()]
        conf = [c.detach().cpu().numpy() for c in scene.im_conf]   # raw, max over pairs
        c2w = [c.detach().cpu().numpy() for c in scene.get_im_poses()]

    crops = []
    for path, img in zip(image_paths, scene.imgs):
        crop, hw = dust3r_crop(*_photo(path).size, size=image_size)
        assert hw == img.shape[:2], f"dust3r_crop() disagrees with load_images(): {hw} vs {img.shape[:2]}"
        crops.append(crop)

    model.to("cpu")
    torch.cuda.empty_cache()
    return Recon(backend="dust3r", imgs=list(scene.imgs), pts3d=pts3d, depth=depth,
                 conf=conf, crops=crops, cams2world=c2w, seconds=seconds)


# ==================================================================================================
# PART 3 / 5 · Classified point cloud: label fusion, filtering, export
# Source: c:\Users\krh0381\dust3r\urban3r\classify.py
# ==================================================================================================

"""
Classified 3D point clouds from street photos, with MUSt3R (default) or DUSt3R.

Pipeline
  1. semantics.label_image() gives per-pixel class probabilities for each
     photo (SegFormer + Grounding DINO + SAM2), once, on the original photo.
  2. reconstruct.reconstruct() gives one pointmap per view, all in one world
     frame (MUSt3R in one pass, DUSt3R with pairwise inference + alignment).
  3. The probabilities are mapped onto the model's pixel grid, then fused
     across views in 3D: each point averages its own probabilities with those
     of its nearest neighbour in every other view that sees the same surface.
  4. A point is kept if its geometry is confident, its fused class is clear,
     and it is not smeared across a depth jump at a class boundary.
  5. Export (PLY, LAS, label maps) and visualisation.
  6. Optional (--fill-facade): facade_fill.py removes the trees and other
     objects in front of the main facade, in both photos (tree-free photos);
     final_cloud.py reconstructs the tree-free photos in 3D and adds the
     facade they show behind the trees to this cloud: the final cloud.

Classes: 1 road (road, sidewalk, grass and lawn), 2 building, 3 vegetation
(whole trees: trunk, branches and leaves, plus bushes and hedges). 0 is
unlabeled: sky, cars, people, signs, poles and anything else are removed.

Jupyter: paste this whole file into one cell and run it, or import it:
    import sys; sys.path.insert(0, r"C:\\Users\\krh0381\\dust3r")
    from urban3r.classify import resolve_images, run, visualize, open3d_viewer
    result = run(resolve_images(["pantry_1.png", "pantry_2.png"]), "my_3d_output/must3r_pantry")
The Open3D window blocks the cell until you close it (press Q or Esc).

Command line (from the repo root):
  python -m urban3r.classify                      # MUSt3R on pantry_1/2
  python -m urban3r.classify --backend dust3r
  python -m urban3r.classify --images pantry_1.png pantry_2.png pantry_3.png
  python -m urban3r.classify --fill-facade        # + tree-free photos, complete facade
  python -m urban3r.compare                       # both backends, same labels
"""
import argparse
import json
import os
import sys
import time

import cv2
import laspy
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from matplotlib.patches import Patch
from scipy.spatial import cKDTree

# =========================================================================
# Paths: make this repo importable (same approach as the notebook)
# =========================================================================
NOTEBOOK_DIR = os.getcwd()
REPO_PATH = r"C:\Users\krh0381\dust3r"
DOWNLOADS_DIR = os.path.join(os.path.expanduser("~"), "Downloads")
if os.path.isdir(REPO_PATH) and REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

from urban3r.reconstruct import reconstruct  # noqa: E402
from urban3r.semantics import (CLASS_COLORS, CLASS_NAMES, label_image,  # noqa: E402
                               release_labelers, to_grid)

R_CV_TO_ZUP = np.array([[1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, -1.0, 0.0]])


def resolve_images(names):
    """Turn bare names like 'pantry_1.png' into full paths.

    Looks in the notebook folder, the working directory and Downloads.
    """
    paths = []
    for name in names:
        if os.path.isabs(name) and os.path.isfile(name):
            paths.append(name)
            continue
        for d in (NOTEBOOK_DIR, os.getcwd(), DOWNLOADS_DIR):
            cand = os.path.join(d, name)
            if os.path.isfile(cand):
                paths.append(os.path.abspath(cand))
                break
        else:
            raise FileNotFoundError(f"Could not find '{name}' in {NOTEBOOK_DIR}, "
                                    f"the working directory or {DOWNLOADS_DIR}")
    return paths


# =========================================================================
# Step 1: 2D labels for every photo
# =========================================================================
def label_photos(image_paths, device):
    """semantics.label_image() for every photo. Reusable across backends."""
    labels = []
    for i, path in enumerate(image_paths):
        t_view = time.perf_counter()
        print(f"      Photo {i}: {os.path.basename(path)}")
        labels.append(label_image(path, device))
        print(f"      Photo {i} done in {time.perf_counter() - t_view:.1f} s")
    release_labelers()
    return labels


# =========================================================================
# Step 3: cross-view fusion in 3D
# =========================================================================
def fuse_labels(rec, probs, valid, tol=0.02):
    """Average the class probabilities of every view that sees each 3D point.

    All pointmaps share one world frame, so finding a point in another view is
    a nearest-neighbour search in 3D, with no camera model involved. A point
    of view i is matched in view j if j's nearest confident point lies within
    `tol` x the point's depth. Where j sees an occluder instead, its nearest
    point is farther away, so occluded points get no vote from j. The views
    agree to about 1% of depth (compare.py, cross-view gap), so tol = 2%
    keeps real matches but not a tree standing 3% in front of a facade.
    Returns per view HxWxK fused probabilities.
    """
    n, K = len(probs), probs[0].shape[-1]
    trees = [cKDTree(rec.pts3d[j][valid[j]]) for j in range(n)]
    vals = [probs[j][valid[j]] for j in range(n)]

    fused = []
    for i in range(n):
        acc = probs[i].reshape(-1, K).copy()
        P = rec.pts3d[i].reshape(-1, 3)
        r = tol * rec.depth[i].reshape(-1)
        for j in range(n):
            if j == i or len(vals[j]) == 0:
                continue
            d, idx = trees[j].query(P, workers=-1)
            hit = d <= r
            acc[hit] += vals[j][idx[hit]]
        fused.append((acc / acc.sum(axis=1, keepdims=True)).reshape(probs[i].shape))
    return fused


# =========================================================================
# Step 4: which points to keep
# =========================================================================
def class_edges(label, px):
    """True where a pixel is within `px` px of a change of class (or of unlabeled)."""
    label = np.ascontiguousarray(label)
    edge = cv2.morphologyEx(label, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    if px > 0:
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((2 * px + 1,) * 2, np.uint8)) > 0
    return edge


def depth_edges(depth, px, rel):
    """True where depth varies by more than `rel` (relative) within `px` px."""
    k = np.ones((2 * px + 1,) * 2, np.uint8)
    depth = np.ascontiguousarray(depth, dtype=np.float32)
    dmax, dmin = cv2.dilate(depth, k), cv2.erode(depth, k)
    return (dmax - dmin) > rel * np.maximum(dmin, 1e-6)


def classify_points(rec, probs, conf_thr=3.0, min_label_prob=0.5, vote_tol=0.02,
                    edge_px=2, edge_rel=0.1):
    """Fuse the labels and decide which points to keep.

    The network smooths depth across an occlusion, so the pixels next to it
    land between the foreground and the background, with the wrong class.
    They are dropped where a class boundary and a depth jump meet. A class
    boundary with continuous depth (trunk on grass, facade on sidewalk) and a
    depth jump inside one class (tree in front of tree) keep their points,
    unlike a plain band around every class boundary, which also ate thin
    trunks and branches.
    Returns per view the fused class map (HxW uint8) and the keep mask (HxW bool).
    """
    confident = [c >= conf_thr for c in rec.conf]
    fused = fuse_labels(rec, probs, confident, tol=vote_tol)

    labels, keep = [], []
    for i, f in enumerate(fused):
        label = f.argmax(axis=-1).astype(np.uint8)
        smear = class_edges(label, edge_px) & depth_edges(rec.depth[i], edge_px, edge_rel)
        k = confident[i] & (f.max(axis=-1) >= min_label_prob) & (label > 0) & ~smear
        labels.append(label)
        keep.append(k)
        print(f"      View {i}: keep {k.mean():.0%} of pixels (confident {confident[i].mean():.0%}, "
              f"smeared {smear.mean():.1%})")
        if confident[i].mean() < 0.05:
            print(f"      View {i}: almost nothing is confident. Does this photo overlap the others?")
    return labels, keep


# =========================================================================
# Step 5: export
# =========================================================================
def to_z_up(xyz):
    return xyz @ R_CV_TO_ZUP.T


def export(rec, labels, keep, output_dir, las_scale=1e-6, sor=True):
    """Write the classified cloud to disk. Returns the points, colours and classes."""
    xyz = to_z_up(np.concatenate([p[k] for p, k in zip(rec.pts3d, keep)]))
    rgb = np.clip(np.concatenate([im[k] for im, k in zip(rec.imgs, keep)]), 0, 1)
    cls = np.concatenate([lab[k] for lab, k in zip(labels, keep)])

    if sor and len(xyz) > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        _, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        xyz, rgb, cls = xyz[ind], rgb[ind], cls[ind]

    os.makedirs(output_dir, exist_ok=True)

    # PLY in image colours
    pcd_rgb = o3d.geometry.PointCloud()
    pcd_rgb.points = o3d.utility.Vector3dVector(xyz)
    pcd_rgb.colors = o3d.utility.Vector3dVector(rgb)
    o3d.io.write_point_cloud(os.path.join(output_dir, "classified_rgb.ply"), pcd_rgb)

    # PLY coloured by class
    pcd_cls = o3d.geometry.PointCloud()
    pcd_cls.points = o3d.utility.Vector3dVector(xyz)
    pcd_cls.colors = o3d.utility.Vector3dVector(CLASS_COLORS[cls])
    o3d.io.write_point_cloud(os.path.join(output_dir, "classified_by_class.ply"), pcd_cls)

    # LAS with the class in the classification field
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets = xyz.min(axis=0)
    header.scales = np.array([las_scale] * 3)
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.red = (rgb[:, 0] * 65535).astype(np.uint16)
    las.green = (rgb[:, 1] * 65535).astype(np.uint16)
    las.blue = (rgb[:, 2] * 65535).astype(np.uint16)
    las.classification = cls
    las.write(os.path.join(output_dir, "classified.las"))

    # Per-view label maps of the kept points, reusable as training labels
    np.savez_compressed(os.path.join(output_dir, "view_labels.npz"),
                        **{f"view{i}": np.where(k, lab, 0).astype(np.uint8)
                           for i, (lab, k) in enumerate(zip(labels, keep))})

    legend = {str(k): v for k, v in CLASS_NAMES.items()}
    with open(os.path.join(output_dir, "legend.json"), "w") as fh:
        json.dump(legend, fh, indent=2)

    counts = np.bincount(cls, minlength=len(CLASS_COLORS))
    print(f"      Exported {len(xyz):,} classified points:")
    for cid, name in CLASS_NAMES.items():
        if cid:
            print(f"        {name:>10} ({cid}): {counts[cid]:,}")
    return xyz, rgb, cls


# =========================================================================
# Visualisation
# =========================================================================
def overlay(img, label):
    out = img.copy()
    m = label > 0
    out[m] = 0.45 * img[m] + 0.55 * CLASS_COLORS[label[m]]
    return out


def visualize(result, color_by="class", max_points=40000, save_dir=None, show=True):
    """Per view: the photo, the 2D labels, and the points kept in 3D. Then the cloud.

    color_by: "class" colours the 3D points by label, "rgb" uses the photo colours.
    """
    imgs, labels2d, kept = result["imgs"], result["labels2d"], result["fused"]
    backend = result["backend"]
    legend = [Patch(color=CLASS_COLORS[cid], label=CLASS_NAMES[cid])
              for cid in CLASS_NAMES if cid]

    # ---- 2D: photo, 2D labels, kept 3D points per view -------------------
    n = len(imgs)
    fig2, axes = plt.subplots(n, 3, figsize=(18, 4.2 * n), squeeze=False)
    for i in range(n):
        for ax, im, title in zip(axes[i], (imgs[i], overlay(imgs[i], labels2d[i]),
                                           overlay(imgs[i], kept[i])),
                                 ("input", "2D labels", f"kept in 3D ({backend})")):
            ax.imshow(im)
            ax.set_title(f"View {i}: {title}")
            ax.axis("off")
    fig2.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False)
    fig2.tight_layout(rect=(0, 0.04, 1, 1))
    if save_dir:
        fig2.savefig(os.path.join(save_dir, "views_overlay.png"), dpi=150, bbox_inches="tight")

    # ---- 3D: the classified cloud ---------------------------------------
    xyz, rgb, cls = result["xyz"], result["rgb"], result["cls"]
    step = max(1, len(xyz) // max_points)
    sx = xyz[::step]
    colors = CLASS_COLORS[cls[::step]] if color_by == "class" else rgb[::step]

    fig3 = plt.figure(figsize=(10, 8))
    ax = fig3.add_subplot(projection="3d")
    ax.scatter(sx[:, 0], sx[:, 1], sx[:, 2], c=colors, s=0.8, alpha=0.9)
    ax.set_xlabel("X")
    ax.set_ylabel("Y (depth)")
    ax.set_zlabel("Z (up)")
    ax.set_title(f"{backend}: {len(xyz):,} classified points "
                 f"({len(sx):,} shown, colour = {color_by})")
    ax.set_box_aspect(np.ptp(sx, axis=0))
    ax.view_init(elev=18, azim=-60)
    if color_by == "class":
        ax.legend(handles=legend, loc="upper left")
    if save_dir:
        fig3.savefig(os.path.join(save_dir, "cloud_3d.png"), dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    return fig2, fig3


def open3d_viewer(result=None, color_mode="class", ply_path=None):
    """Interactive Open3D window for the classified cloud.

    Uses the in-memory result if given, otherwise loads ply_path from disk.
    Controls: left drag rotate, wheel zoom, shift + left drag pan, [ / ] point size,
    R reset view, Q or Esc close the window and return to the notebook.
    """
    title = "Classified 3D Point Cloud"
    if result is not None:
        xyz, rgb, cls = result["xyz"], result["rgb"], result["cls"]
        pcd_view = o3d.geometry.PointCloud()
        pcd_view.points = o3d.utility.Vector3dVector(xyz)
        if color_mode == "class":
            pcd_view.colors = o3d.utility.Vector3dVector(CLASS_COLORS[cls])
        else:
            pcd_view.colors = o3d.utility.Vector3dVector(rgb)
        title += f" ({result['backend']})"
    else:
        print(f"Loading from disk: {ply_path}")
        pcd_view = o3d.io.read_point_cloud(ply_path)
        xyz = np.asarray(pcd_view.points)

    if len(xyz) == 0:
        print("No points to show.")
        return

    # Coordinate frame: red = X, green = Y, blue = Z (up)
    extent = float(np.max(xyz.max(axis=0) - xyz.min(axis=0)))
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=extent * 0.15, origin=xyz.min(axis=0))

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=800)
    vis.add_geometry(pcd_view)
    vis.add_geometry(frame)

    opt = vis.get_render_option()
    opt.point_size = 2.5
    opt.background_color = np.array([0.08, 0.08, 0.10])
    opt.show_coordinate_frame = False

    vis.run()
    vis.destroy_window()


# =========================================================================
# Main
# =========================================================================
def run(image_paths, output_dir, backend="must3r", image_size=512, conf_thr=3.0,
        min_label_prob=0.5, vote_tol=0.02, edge_px=2, edge_rel=0.1, device=None,
        labels=None, fill_facade=False):
    """Run the full pipeline. Returns a dict for the viewers.

    labels: the result of label_photos() for the same photos, to skip step 1
    (compare.py labels once and runs both backends on the same labels).
    fill_facade: also run facade_fill (tree-free photos, written to
    output_dir/facade_fill, returned as "facade") and final_cloud (the
    tree-free photos in 3D for the facade behind the trees, merged with this
    cloud: output_dir/final_cloud, returned as "final").
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)
    steps = 6 if fill_facade else 4
    times = {}

    t = time.perf_counter()
    if labels is None:
        print(f"[1/{steps}] Labelling each photo (SegFormer + Grounding DINO + SAM2) ...")
        labels = label_photos(image_paths, device)
    times["label"] = time.perf_counter() - t

    t = time.perf_counter()
    print(f"[2/{steps}] Reconstructing with {backend} ...")
    rec = reconstruct(backend, image_paths, device, image_size)
    times["reconstruct"] = time.perf_counter() - t

    t = time.perf_counter()
    print(f"[3/{steps}] Fusing labels across views in 3D and filtering ...")
    probs = [to_grid(prob, scale, crop, img.shape[:2])
             for (prob, scale), crop, img in zip(labels, rec.crops, rec.imgs)]
    fused, keep = classify_points(rec, probs, conf_thr, min_label_prob, vote_tol,
                                  edge_px, edge_rel)
    times["fuse"] = time.perf_counter() - t

    t = time.perf_counter()
    print(f"[4/{steps}] Exporting ...")
    xyz, rgb, cls = export(rec, fused, keep, output_dir)
    times["export"] = time.perf_counter() - t

    result = {"backend": backend, "rec": rec, "imgs": rec.imgs,
              "labels2d": [p.argmax(axis=-1).astype(np.uint8) for p in probs],
              "fused": [np.where(k, f, 0).astype(np.uint8) for f, k in zip(fused, keep)],
              "labels3d": fused, "labels": labels, "image_paths": image_paths,
              "image_size": image_size, "keep": keep, "xyz": xyz, "rgb": rgb, "cls": cls,
              "output_dir": output_dir, "times": times}

    if fill_facade:
        from urban3r.facade_fill import fill_facade as run_facade_fill, photo_inputs, tree_masks
        t = time.perf_counter()
        print(f"[5/{steps}] Filling the facade behind trees and objects ...")
        photos = photo_inputs(image_paths, labels)
        trees = tree_masks(image_paths, [p.shape[:2] for p, _ in photos], device)
        result["facade"] = run_facade_fill(rec, fused, keep, output_dir, photos=photos,
                                           cloud=(xyz, rgb, cls), trees=trees,
                                           conf_thr=conf_thr, device=device)
        times["facade"] = time.perf_counter() - t

        from urban3r.final_cloud import build_final_cloud
        t = time.perf_counter()
        print(f"[6/{steps}] Final cloud: the tree-free photos in 3D for the hidden facade ...")
        result["final"] = build_final_cloud(result, conf_thr=conf_thr, device=device)
        times["final"] = time.perf_counter() - t

    print("Timing (s): " + ", ".join(f"{k} {v:.1f}" for k, v in times.items()))
    return result


if __name__ == "__main__":
    # Runs in Jupyter too: __name__ is "__main__" in a notebook cell, and
    # parse_known_args() ignores the kernel's own arguments.
    ap = argparse.ArgumentParser(description="Classified 3D point cloud from street photos")
    ap.add_argument("--backend", default="must3r", choices=["must3r", "dust3r"])
    ap.add_argument("--images", nargs="+", default=["pantry_1.png", "pantry_2.png"])
    ap.add_argument("--out", default=None, help="default: my_3d_output/classified_pantry_<backend>")
    ap.add_argument("--no-viewer", action="store_true", help="skip the Open3D window")
    ap.add_argument("--fill-facade", action="store_true",
                    help="also make tree-free photos, and the final cloud with the facade behind the trees")
    args, _ = ap.parse_known_args()

    paths = resolve_images(args.images)
    out_dir = args.out or os.path.join(NOTEBOOK_DIR, "my_3d_output",
                                       f"classified_pantry_{args.backend}")
    result = run(paths, out_dir, backend=args.backend, fill_facade=args.fill_facade)
    visualize(result, color_by="class", save_dir=out_dir, show=not args.no_viewer)

    # Interactive window last. The cell waits here until you close it.
    if not args.no_viewer:
        open3d_viewer(result, color_mode="class")


# ==================================================================================================
# PART 4 / 5 · Facade fill: wall plane, tree-free photos, hidden wall
# Source: c:\Users\krh0381\dust3r\urban3r\facade_fill.py
# ==================================================================================================

"""
Facade fill: tree-free photos and a complete building facade in 3D.

Trees, people and other objects in front of a building hide parts of its
facade, so the classified cloud has holes in the wall behind them. This
module fills those holes, starting from what classify.py already computed
(the reconstruction, the fused labels and the keep masks). The only new
network is the inpainting model.

  1. Wall plane. A RANSAC plane through the confident building points of all
     views. Facades are flat to a few % of depth (pantry: 82% of building
     points within 2%), so a plane is a good model of the hidden wall, and it
     keeps the filled part regular.
  2. Straight-on wall texture. Every photo is projected onto the plane, as
     if the wall had been scanned head-on. For every spot on the wall, each
     view says what its ray meets first (STATUS_NAMES): the wall, an occluder
     in front of it, the ground, the sky, ... A spot that any view sees
     takes that view's real colour, so a patch hidden in one photo but
     visible in the other is filled with real pixels first. Behind a bare
     tree, the wall seen between the branches is real colour too
     (see_through_wall).
  3. Inpainting. Only what no view saw goes to LaMa (big-lama), once, on the
     straight-on texture, where window rows are straight and evenly spaced.
  4. Tree-free photos. The completed texture is projected back into every
     photo and replaces the occluders in front of the wall. The photos agree
     with each other, because they show the same texture. A tree that hides
     part of the wall is then removed whole (its trunk beside the building,
     its crown against the sky): LaMa fills what is behind those parts in
     the photo itself, since that is not the wall (remove_whole_trees).
  5. Complete facade in 3D. Wall spots that no view saw clearly get a point
     on the plane, coloured from the texture. Real points are untouched,
     trees included: a tree keeps its points, and the wall now continues
     behind it.

Every replaced pixel and every new point carries a source flag
(SOURCE_NAMES): 0 observed, 1 real wall colour (re-projected from a view
that saw it, or seen between branches), 2 filled by LaMa, and, in the
photos only, 3 the rest of a removed tree, filled by LaMa in the photo.

Two grids are in play. Labels, depth and confidence live on the 3D model's
grid (512 px wide for MUSt3R); colours come from the photos (pantry: 1332 px
wide), so the texture and the tree-free photos keep the photos' detail.
Each photo gets its own pinhole camera: the one fitted to the model's
pointmap, scaled by the model's crop of the photo.

Usage (from the repo root):
  python -m urban3r.classify --fill-facade
  python -m urban3r.facade_fill my_3d_output/classified_pantry_must3r   # score the inpainting
or in Python, after classify.run():
  from urban3r.facade_fill import fill_facade, photo_inputs, tree_masks
  photos = photo_inputs(result["image_paths"], result["labels"])
  out = fill_facade(result["rec"], result["labels3d"], result["keep"], out_dir,
                    photos=photos, cloud=(result["xyz"], result["rgb"], result["cls"]),
                    trees=tree_masks(result["image_paths"], [p.shape[:2] for p, _ in photos], "cuda"))
"""
import hashlib
import json
import os
import time
from dataclasses import dataclass

import cv2
import laspy
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from matplotlib.patches import Patch
from scipy import ndimage

from urban3r.semantics import (CLASS_COLORS, CLASS_IDS, CLASS_NAMES, COLOUR_DIST,
                               colour_dist, colour_model)

FACADE_TOL = 0.04         # on the wall: |depth - wall depth| <= 4% of the depth
PLANE_TOL = 0.02          # RANSAC inlier band for the plane fit (2% of depth)
HALO_PX = 3               # photo px: the occluder mask grows by this much (mixed edge pixels)
SOFT_WEIGHT = 0.3         # blend weight of see-through / low-confidence wall colour
SMOOTH_MAX = 12.0         # L* std in 5x5: above this a vegetation pixel is foliage, not wall
NOWALL_MIN_FRAC = 0.002   # "no wall here" blobs smaller than this share of the texture are noise
MAX_TEXTURE_SIDE = 2048
LAMA_MAX_SIDE = 2048      # larger textures are inpainted at this size, then upsampled

LAMA_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
LAMA_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"

# What a view's ray meets first, where it crosses the wall plane
OUT, WALL, FAINT, OCCLUDED, GROUND, SKY, BEHIND, FRONT, UNSURE = range(9)
STATUS_NAMES = {
    OUT: "outside the photo",
    WALL: "wall (confident building on the plane)",
    FAINT: "building, low confidence (e.g. the roof edge)",
    OCCLUDED: "occluder in front (tree, person, sign)",
    GROUND: "ground (the ray hits the street first)",
    SKY: "sky",
    BEHIND: "behind the wall (a gap, or a building further back)",
    FRONT: "another structure in front (porch, side wing)",
    UNSURE: "near the wall, not a building pixel",
}
STATUS_COLORS = np.array([
    [0.15, 0.15, 0.15],   # OUT
    [1.00, 0.00, 1.00],   # WALL       magenta, as the building class
    [1.00, 0.65, 1.00],   # FAINT      light magenta
    [0.00, 0.85, 0.00],   # OCCLUDED   green
    [0.00, 0.31, 1.00],   # GROUND     blue, as the road class
    [0.55, 0.85, 1.00],   # SKY        light blue
    [1.00, 0.85, 0.00],   # BEHIND     yellow
    [1.00, 0.45, 0.00],   # FRONT      orange
    [0.60, 0.60, 0.60],   # UNSURE     grey
])
NO_WALL = (GROUND, SKY, BEHIND, FRONT)    # evidence that there is no visible wall here
COULD_BE_WALL = (WALL, FAINT, OCCLUDED, FRONT, UNSURE)   # what the texture grid must cover

# STATUS_TABLE[label, zone, sure]: zone 0 = in front of the wall, 1 = on it,
# 2 = behind it (FACADE_TOL decides); sure = MUSt3R confidence >= conf_thr.
# Three rows need care. Unlabeled covers both the sky and the dropped
# objects: MUSt3R gives the sky a low confidence but an arbitrary depth (in
# front of the wall in pantry view 0), so a low-confidence unlabeled pixel is
# sky wherever it lands, and only a confident one is an object. Vegetation
# hides the wall at any depth except confidently behind it (a tree in a gap).
# A low-confidence building pixel on the plane is still this wall: it marks
# where the wall is (the roof edge against the sky is often one). Off the
# plane it may be another building, so it only says "unsure".
STATUS_TABLE = np.zeros((4, 3, 2), np.uint8)
STATUS_TABLE[CLASS_IDS["unlabeled"]] = [[SKY, OCCLUDED], [SKY, UNSURE], [SKY, BEHIND]]
STATUS_TABLE[CLASS_IDS["road"]] = [[GROUND, GROUND], [GROUND, GROUND], [BEHIND, BEHIND]]
STATUS_TABLE[CLASS_IDS["building"]] = [[UNSURE, FRONT], [FAINT, WALL], [UNSURE, BEHIND]]
STATUS_TABLE[CLASS_IDS["vegetation"]] = [[OCCLUDED, OCCLUDED], [UNSURE, UNSURE], [OCCLUDED, BEHIND]]

# Classes whose pixels are replaced in the tree-free photos
OCCLUDER_CLASSES = (CLASS_IDS["unlabeled"], CLASS_IDS["vegetation"])

SOURCE_NAMES = {0: "observed", 1: "real wall colour", 2: "filled by LaMa",
                3: "beside the wall, filled by LaMa in the photo"}
SOURCE_COLORS = np.array([
    [0.55, 0.55, 0.55],   # observed
    [0.10, 0.60, 1.00],   # real wall colour, from a view that saw it
    [1.00, 0.45, 0.00],   # inpainted wall
    [0.65, 0.25, 0.95],   # inpainted background (rest of a removed tree)
])
TREE_GROW_PX = 9          # photo px: a SAM2 tree mask grows by this much (it is coarse at the twigs)
BG_MAX_SIDE = 512         # LaMa size for the background behind removed trees (see remove_whole_trees)

K3 = np.ones((3, 3), np.uint8)
_LAMA = {}


# =========================================================================
# Step 1: cameras and the wall plane
# =========================================================================
@dataclass
class Camera:
    """Pinhole camera: one focal length, principal point, pose."""
    f: float
    cx: float
    cy: float
    R: np.ndarray   # 3x3 camera-to-world rotation
    C: np.ndarray   # camera centre in the world frame
    H: int
    W: int

    def project(self, X):
        """World points (..., 3) -> pixel x, pixel y, depth z."""
        loc = (X - self.C) @ self.R
        z = loc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.f * loc[..., 0] / z + self.cx, self.f * loc[..., 1] / z + self.cy, z

    def rays(self):
        """HxWx3 world direction of every pixel's ray, scaled to depth 1."""
        v, u = np.mgrid[0:self.H, 0:self.W].astype(np.float64)
        d = np.stack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones_like(u)], axis=-1)
        return d @ self.R.T

    def for_photo(self, crop, photo_hw):
        """The same camera on the photo, given the model's crop (x0, y0, x1, y1) of it.

        Model pixel u covers photo pixels x0 + [u, u + 1] * sx (a plain
        resize of the crop), so its centre is at x0 + (u + 0.5) * sx - 0.5.
        """
        x0, y0, x1, y1 = crop
        sx, sy = (x1 - x0) / self.W, (y1 - y0) / self.H
        return Camera(f=self.f * (sx + sy) / 2, cx=x0 + (self.cx + 0.5) * sx - 0.5,
                      cy=y0 + (self.cy + 0.5) * sy - 0.5, R=self.R, C=self.C,
                      H=int(photo_hw[0]), W=int(photo_hw[1]))


def fit_camera(pts3d, c2w, conf, conf_thr):
    """Focal length and principal point that best explain the pointmap.

    MUSt3R and DUSt3R predict 3D points, not cameras. In the camera frame a
    pixel (u, v) should see a point with u = f X/Z + cx and v = f Y/Z + cy,
    which is linear in (f, cx, cy): a least-squares fit over the confident
    pixels. Returns the camera and the median reprojection error in pixels.
    """
    H, W = conf.shape
    R, C = c2w[:3, :3].astype(np.float64), c2w[:3, 3].astype(np.float64)
    loc = (pts3d.reshape(-1, 3).astype(np.float64) - C) @ R
    m = (conf.reshape(-1) >= conf_thr) & (loc[:, 2] > 1e-6)
    if m.sum() < 100:
        m = loc[:, 2] > 1e-6
    xn, yn = loc[m, 0] / loc[m, 2], loc[m, 1] / loc[m, 2]
    v, u = np.divmod(np.flatnonzero(m), W)
    A = np.zeros((2 * len(xn), 3))
    A[0::2, 0], A[0::2, 1] = xn, 1
    A[1::2, 0], A[1::2, 2] = yn, 1
    b = np.empty(2 * len(xn))
    b[0::2], b[1::2] = u, v
    (f, cx, cy), *_ = np.linalg.lstsq(A, b, rcond=None)
    err = np.hypot(f * xn + cx - u, f * yn + cy - v)
    return Camera(float(f), float(cx), float(cy), R, C, H, W), float(np.median(err))


def ransac_plane(P, Z, tol, iters=1000, seed=0):
    """Plane with the most points within tol x depth, refined by least squares.

    The band is relative to each point's depth because MUSt3R's depth error
    grows with distance, and its scale is arbitrary. Returns (n, d, inliers)
    for the plane n.X + d = 0.
    """
    rng = np.random.default_rng(seed)
    best, best_n, best_p = -1, None, None
    for idx in rng.integers(0, len(P), (iters, 3)):
        s = P[idx]
        nrm = np.cross(s[1] - s[0], s[2] - s[0])
        length = np.linalg.norm(nrm)
        if length < 1e-12:
            continue
        nrm /= length
        count = np.count_nonzero(np.abs((P - s[0]) @ nrm) < tol * Z)
        if count > best:
            best, best_n, best_p = count, nrm, s[0]
    inl = np.abs((P - best_p) @ best_n) < tol * Z
    for _ in range(2):
        c = P[inl].mean(axis=0)
        nrm = np.linalg.svd(P[inl] - c, full_matrices=False)[2][2]
        inl = np.abs((P - c) @ nrm) < tol * Z
    return nrm, -float(nrm @ c), inl


@dataclass
class Wall:
    """The facade plane, with a grid of square cells on it (the texture).

    Cell (row r, col c) is at o + c * cell * ex + r * cell * ey: ex runs
    along the wall to the right as seen from the cameras, ey runs down it.
    """
    n: np.ndarray       # unit normal, pointing to the cameras
    d: float            # the plane is n.X + d = 0
    o: np.ndarray       # world position of cell (0, 0), top left
    ex: np.ndarray
    ey: np.ndarray
    cell: float         # cell size in world units, about one photo pixel on the wall
    rows: int
    cols: int
    inlier_frac: float  # share of building points within PLANE_TOL of the plane

    def cell_of(self, X):
        """Fractional (col, row) of world points that lie on the plane."""
        q = X - self.o
        return q @ self.ex / self.cell, q @ self.ey / self.cell

    def points(self):
        """rows x cols x 3 world position of every cell centre."""
        r, c = np.mgrid[0:self.rows, 0:self.cols].astype(np.float64)
        return self.o + (c[..., None] * self.ex + r[..., None] * self.ey) * self.cell

    def set_extent(self, X, margin=0.03):
        """Make the grid cover the plane points X (N x 3), 1-99 percentile + margin.

        Called with every point where a ray could meet the wall, the trees in
        front of it included: the hidden top floors must be on the grid, even
        where no view saw them.
        """
        q = X - self.o
        a, b = q @ self.ex, q @ self.ey          # world units along and down the wall
        a0, a1 = np.percentile(a, [1, 99])
        b0, b1 = np.percentile(b, [1, 99])
        a0, a1 = a0 - margin * (a1 - a0), a1 + margin * (a1 - a0)
        b0, b1 = b0 - margin * (b1 - b0), b1 + margin * (b1 - b0)
        self.cell = max(self.cell, max(a1 - a0, b1 - b0) / MAX_TEXTURE_SIDE)
        self.o = self.o + a0 * self.ex + b0 * self.ey
        self.cols = int(np.ceil((a1 - a0) / self.cell)) + 1
        self.rows = int(np.ceil((b1 - b0) / self.cell)) + 1


def fit_wall(rec, labels, keep, cams, tol=PLANE_TOL):
    """RANSAC plane through the kept building points of all views.

    The cell size is one model pixel on the wall at the median depth; the
    caller refines it to one photo pixel. The grid's extent is set later
    (Wall.set_extent), from what the views see.
    """
    bld = CLASS_IDS["building"]
    sel = [k & (lab == bld) for lab, k in zip(labels, keep)]
    P = np.concatenate([p[s] for p, s in zip(rec.pts3d, sel)]).astype(np.float64)
    Z = np.concatenate([z[s] for z, s in zip(rec.depth, sel)]).astype(np.float64)
    foc = np.concatenate([np.full(s.sum(), c.f) for c, s in zip(cams, sel)])
    if len(P) < 500:
        return None
    n, d, inl = ransac_plane(P, Z, tol)
    if n @ cams[0].C + d < 0:          # normal towards the cameras
        n, d = -n, -d

    down = np.mean([c.R[:, 1] for c in cams], axis=0)    # the cameras' y axis points down
    ey = down - (down @ n) * n
    ey /= np.linalg.norm(ey)
    ex = np.cross(n, ey)

    c0 = P[inl].mean(axis=0)
    return Wall(n=n, d=float(d), o=c0 - (n @ c0 + d) * n, ex=ex, ey=ey,
                cell=float(np.median(Z[inl] / foc[inl])), rows=0, cols=0,
                inlier_frac=float(inl.mean()))


# =========================================================================
# Step 2: what each view sees on the wall, and the real texture
# =========================================================================
def ray_plane(cam, wall):
    """Where each pixel's ray crosses the wall plane.

    Returns its depth t along the ray (the rays have depth 1, so t is the
    depth the wall would have at that pixel), the HxWx3 point (NaN where the
    ray misses the plane) and the hit mask.
    """
    rays = cam.rays()
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -(wall.n @ cam.C + wall.d) / (rays @ wall.n)
    hit = np.isfinite(t) & (t > 0)
    X = np.where(hit[..., None], cam.C + np.where(hit, t, 0)[..., None] * rays, np.nan)
    return t, X, hit


def pixel_status(cam, wall, depth, label, conf, conf_thr, tol=FACADE_TOL):
    """For every model pixel: what its ray meets, compared with the wall.

    The pixel's own depth says whether its surface is in front of the wall,
    on it or behind it (within tol x the wall's depth there), and its label
    and confidence say what it is (STATUS_TABLE). Returns the HxW status and
    the HxWx3 point where each ray crosses the plane.
    """
    t, X, hit = ray_plane(cam, wall)
    rel = np.zeros_like(t)
    rel[hit] = (depth[hit] - t[hit]) / t[hit]
    zone = np.where(rel < -tol, 0, np.where(rel > tol, 2, 1))
    sure = (conf >= conf_thr).astype(np.intp)
    st = STATUS_TABLE[np.clip(label, 0, 3), zone, sure]
    st[~hit] = OUT
    return st, X


def cell_coords(wall, X):
    """Fractional (col, row) maps for cv2.remap; -1 where the ray misses the plane."""
    col, row = wall.cell_of(X)
    bad = ~np.isfinite(col)
    col[bad], row[bad] = -1, -1
    return col.astype(np.float32), row.astype(np.float32)


def grid_to_photo(grid, crop, photo_hw, fill):
    """Nearest-neighbour copy of a model-grid map onto the photo, `fill` outside the crop."""
    H, W = grid.shape[:2]
    x0, y0, x1, y1 = crop
    sx, sy = (x1 - x0) / W, (y1 - y0) / H
    u = ((np.arange(photo_hw[1]) + 0.5 - x0) / sx - 0.5).astype(np.float32)
    v = ((np.arange(photo_hw[0]) + 0.5 - y0) / sy - 0.5).astype(np.float32)
    mu, mv = np.meshgrid(u, v)
    return cv2.remap(grid, mu, mv, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=fill)


def view_maps(pcam, wall):
    """Where every wall cell falls in this photo: remap coordinates (-1 if not in
    view) and the photo's pixel density there, (f / distance)^2 x cos(angle to
    the normal), which ranks the views by how sharply they see the cell."""
    X = wall.points()
    x, y, z = pcam.project(X)
    inside = (z > 0) & (x >= -0.5) & (x <= pcam.W - 0.5) & (y >= -0.5) & (y <= pcam.H - 0.5)
    ray = X - pcam.C
    dist = np.linalg.norm(ray, axis=-1)
    density = np.where(inside, (pcam.f / dist) ** 2 * np.abs(ray @ wall.n) / dist, 0.0)
    return (np.where(inside, x, -1).astype(np.float32),
            np.where(inside, y, -1).astype(np.float32), density)


def sample(img, mx, my, nearest=False, fill=0):
    """img at the remap coordinates (mx, my); bool images come back as bool."""
    is_bool = img.dtype == bool
    src = img.astype(np.uint8) if is_bool else img
    out = cv2.remap(src, mx, my, cv2.INTER_NEAREST if nearest or is_bool else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    return out > 0 if is_bool else out


def blend(colours, weights, power=4):
    """Weighted mean of the views that see each cell. power > 1 favours the
    sharper view, so a small misalignment between views does not blur."""
    w = np.stack(weights) ** power
    total = w.sum(axis=0)
    tex = np.einsum("nhw,nhwc->hwc", w, np.stack(colours)) / np.maximum(total, 1e-30)[..., None]
    return tex.astype(np.float32), total > 0


def remove_small(mask, min_cells):
    """Drop connected blobs smaller than min_cells."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    return np.isin(lab, 1 + np.flatnonzero(sizes >= min_cells))


def roof_edge_cells(label, status, col, row, wall, gap=3):
    """Wall cells where a photo sees the roof edge: a building pixel with sky
    within `gap` pixels above it. Its depth is often off (MUSt3R pulls the
    roof edge towards the crowns), but where its ray crosses the plane is
    still the right spot on the wall. Returns (cols, rows) as float arrays."""
    sky = status == SKY
    above = np.zeros_like(sky)
    for dy in range(1, gap + 1):
        above[dy:] |= sky[:-dy]
    edge = (label == CLASS_IDS["building"]) & above & (col >= 0)
    c, r = col[edge], row[edge]
    ok = (c >= 0) & (c < wall.cols) & (r >= 0) & (r < wall.rows)
    return c[ok].astype(float), r[ok].astype(float)


def fit_roofline(cols, rows, tol, min_inliers=20, iters=500, seed=0):
    """Straight roofline row = a * col + b through the roof-edge cells (RANSAC).

    On the straight-on texture a roofline is a near-horizontal line (|a| <
    0.2). Stray roof-edge cells (a sign or lamp post with sky behind it) are
    outliers. Returns (a, b), or None with fewer than min_inliers support.
    """
    if len(cols) < min_inliers:
        return None
    rng = np.random.default_rng(seed)
    best, best_inl = 0, None
    for i, j in rng.integers(0, len(cols), (iters, 2)):
        if abs(cols[j] - cols[i]) < 1:
            continue
        a = (rows[j] - rows[i]) / (cols[j] - cols[i])
        if abs(a) > 0.2:
            continue
        inl = np.abs(rows - (rows[i] + a * (cols - cols[i]))) < tol
        if inl.sum() > best:
            best, best_inl = inl.sum(), inl
    if best < min_inliers:
        return None
    a, b = np.polyfit(cols[best_inl], rows[best_inl], 1)
    return float(a), float(b)


def wall_outline(seen, hidden, k, roofline=None):
    """Where the wall is: from its top to its bottom in every column.

    In each column the visible wall spans rows top..bottom. Where the wall
    is hidden just above the top (a crown in front of the roofline) or just
    below the bottom (a trunk in front of the base), that end is not where
    the wall ends, so it is interpolated from the columns where it is seen
    to end against the sky or the ground. Columns where the wall is hidden
    from top to bottom are interpolated the same way. A fitted roofline
    (a, b), if given, sets the top instead.
    """
    rows, cols = seen.shape
    has = seen.any(axis=0)
    cidx = np.flatnonzero(has)
    if len(cidx) < 2:
        return seen.copy()
    top = np.argmax(seen, axis=0)
    bot = rows - 1 - np.argmax(seen[::-1], axis=0)
    ok_top = np.array([has[c] and not hidden[max(0, top[c] - k):top[c], c].any() for c in range(cols)])
    ok_bot = np.array([has[c] and not hidden[bot[c] + 1:bot[c] + 1 + k, c].any() for c in range(cols)])
    cc = np.arange(cols)

    def interp(vals, ok, fallback):
        if ok.sum() == 0:
            return np.full(cols, fallback, float)
        smooth = ndimage.median_filter(vals[ok].astype(float), size=min(9, ok.sum()), mode="nearest")
        return np.interp(cc, cc[ok], smooth)

    T = interp(top, ok_top, top[has].min()) if roofline is None else roofline[0] * cc + roofline[1]
    B = interp(bot, ok_bot, bot[has].max())
    T = np.where(has, np.minimum(T, top), T)      # never cut off wall that is seen
    B = np.where(has, np.maximum(B, bot), B)
    span = (cc >= cidx[0]) & (cc <= cidx[-1])
    rr = np.arange(rows)[:, None]
    return span[None] & (rr >= np.floor(T)[None]) & (rr <= np.ceil(B)[None])


def see_through_wall(photo, label, status, in_region, beside_wall, min_px=500):
    """The wall seen between the branches of a bare tree.

    SegFormer labels a whole crown vegetation, gaps included, and MUSt3R
    smooths the depth of a bare crown into one surface in front of the wall.
    So behind a bare tree the wall pixels look like occluders, although the
    photo shows plenty of wall between the branches.

    Matching them to the colours of the clearly seen wall does not work:
    those are mostly the stone ground floor and dark windows, so the dark
    bark matches the windows and the brick of the upper floors matches
    nothing (the same reason semantics.sky_in_crowns cannot recover the
    facade). Four tests on the photo do work, for a vegetation pixel in
    front of the wall:
      brighter  than the branches: above the Otsu split of the candidates'
                brightness (bark is the dark mode, wall the bright one);
      smooth    its 5x5 neighbourhood varies less than SMOOTH_MAX in L*, as
                a wall does, unlike a crown's light and dark speckle;
      not tree  farther than COLOUR_DIST from this photo's tree colours,
                learned from the crowns beside the wall (against the sky).
                Sunlit leaves can be as bright and, at photo resolution, as
                smooth as brick, but they match their own crown; a bare
                crown is grey bark and sky, which brick does not match
                (pantry: median distance 1.9 for leaves, 5.7 for brick);
      not sky   farther than COLOUR_DIST from this photo's sky colours (sky
                seen through a crown where the wall outline is too wide).
    Dark parts of the wall (windows, shadows) are lost; LaMa fills them.
    """
    cand = (label == CLASS_IDS["vegetation"]) & np.isin(status, (OCCLUDED, UNSURE)) & in_region
    out = np.zeros(label.shape, bool)
    if cand.sum() < min_px:
        return out
    lab = cv2.cvtColor((photo.clip(0, 1) * 255).round().astype(np.uint8),
                       cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    split, _ = cv2.threshold(L[cand].astype(np.uint8)[:, None], 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mean = cv2.blur(L, (5, 5))
    std = np.sqrt(np.maximum(cv2.blur(L * L, (5, 5)) - mean * mean, 0))
    ok = cand & (L > split) & (std < SMOOTH_MAX)
    refs = ((label == CLASS_IDS["vegetation"]) & (status == OCCLUDED) & beside_wall,   # tree
            status == SKY)                                                             # sky
    for ref in refs:
        if ok.any() and ref.sum() >= min_px:
            far = colour_dist(lab[ok].astype(np.float64),
                              colour_model(lab[ref].astype(np.float64), k=4)) >= COLOUR_DIST
            ok[ok] = far
    return ok


# =========================================================================
# Step 3: inpainting
# =========================================================================
def load_lama(device):
    """big-lama (Suvorov et al., WACV 2022) as TorchScript, as IOPaint ships it."""
    if device not in _LAMA:
        path = os.path.join(torch.hub.get_dir(), "checkpoints", "big-lama.pt")
        if not os.path.isfile(path):
            print(f"      Downloading big-lama (~200 MB) to {path} ...")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.hub.download_url_to_file(LAMA_URL, path)
        with open(path, "rb") as fh:
            if hashlib.md5(fh.read()).hexdigest() != LAMA_MD5:
                raise RuntimeError(f"{path} is not the expected big-lama.pt (MD5); delete it and retry")
        _LAMA[device] = torch.jit.load(path, map_location=device).eval()
    return _LAMA[device]


@torch.no_grad()
def inpaint(img, mask, method="lama", device="cuda", max_side=LAMA_MAX_SIDE):
    """Fill mask (HxW bool, True = unknown) in img (HxWx3 float in [0, 1]).

    lama   big-lama. Its Fourier convolutions see the whole image at once,
           which is what lets it continue regular patterns like window rows.
           A texture larger than max_side is filled at max_side (averaging
           only known pixels) and the fill is upsampled, to bound GPU memory.
           Full resolution scored better than 1024 px on pantry (+0.4 dB
           PSNR, 6 of 8 trials of evaluate_inpainting), hence the default.
    telea  OpenCV's classic diffusion fill, as a baseline: it only smears
           the colours at the hole's border inwards.
    """
    if not mask.any():
        return img.copy()
    H, W = mask.shape
    s = max(H, W) / max_side
    if s > 1:
        size = (max(8, round(W / s)), max(8, round(H / s)))
        known = (~mask).astype(np.float32)
        den = cv2.resize(known, size, interpolation=cv2.INTER_AREA)
        num = cv2.resize(img * known[..., None], size, interpolation=cv2.INTER_AREA)
        small = num / np.maximum(den, 1e-6)[..., None]
        filled = inpaint(small, den < 0.5, method, device, max_side)
        up = cv2.resize(filled, (W, H), interpolation=cv2.INTER_CUBIC)
        return np.where(mask[..., None], up.clip(0, 1), img)

    if method == "telea":
        u8 = (img.clip(0, 1) * 255).round().astype(np.uint8)
        out = cv2.inpaint(u8, mask.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        return np.where(mask[..., None], out.astype(np.float32) / 255, img)
    if method != "lama":
        raise ValueError(f"Unknown inpainting method '{method}' (use 'lama' or 'telea')")
    model = load_lama(device)
    ph, pw = (-H) % 8, (-W) % 8            # the network wants multiples of 8
    x = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
    m = np.pad(mask, ((0, ph), (0, pw)), mode="symmetric").astype(np.float32)
    xt = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().to(device)
    mt = torch.from_numpy(m)[None, None].to(device)
    out = model(xt * (1 - mt), mt)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:H, :W]
    return np.where(mask[..., None], out, img)


# =========================================================================
# Step 4: tree-free photos
# =========================================================================
def lookup(grid, col, row, fill=False):
    """grid[row, col] at each pixel's nearest cell, `fill` where off the grid."""
    rows, cols = grid.shape[:2]
    ci, ri = np.rint(col).astype(np.int64), np.rint(row).astype(np.int64)
    ok = (ci >= 0) & (ci < cols) & (ri >= 0) & (ri < rows)
    out = np.full(col.shape, fill, dtype=grid.dtype)
    out[ok] = grid[ri[ok], ci[ok]]
    return out


def treefree_view(photo, occluder, status, col, row, region, texture, real):
    """Replace the occluders in front of the wall with the completed texture.

    A pixel is replaced if it may hide the wall (`occluder`) and its ray
    crosses the wall plane inside `region` (where the wall is, minus where
    some view saw that it is not). The mask grows by HALO_PX and is
    feathered, because the pixels at a crown's edge mix leaves and wall.
    Returns the new photo and the per-pixel source (SOURCE_NAMES).
    """
    inside = lookup(region, col, row) & ~np.isin(status, (BEHIND, SKY))
    occ = inside & occluder
    k = np.ones((2 * HALO_PX + 1,) * 2, np.uint8)
    grown = cv2.dilate(occ.astype(np.uint8), k).astype(bool) & inside
    alpha = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 1.0) * inside
    alpha[occ] = 1.0
    tex = cv2.remap(texture, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = alpha[..., None] * tex + (1 - alpha[..., None]) * photo
    src = np.zeros(occluder.shape, np.uint8)
    rep = alpha > 0.5
    src[rep] = np.where(lookup(real, col, row)[rep], 1, 2)
    return out.clip(0, 1).astype(np.float32), src


def remove_whole_trees(img, src, label, occluder, trees, device, max_side=BG_MAX_SIDE):
    """Remove the rest of every tree that hides part of the wall.

    treefree_view() replaces a tree only where it hides the wall. The rest
    of it stays (the trunk beside the building's corner, the crown against
    the sky, the stump on the lawn), and a tree cut off at the roofline or
    at the corner looks wrong. So a tree that hides any of the wall goes
    whole; trees that hide none stay.

    A "tree" is one Grounding DINO + SAM2 instance (tree_masks), grown by
    TREE_GROW_PX, as SAM2's mask is coarse at the twigs; only its pixels
    labelled vegetation are removed, so the sky and wall seen through it
    stay as context. The vegetation label alone cannot tell trees apart:
    neighbouring crowns overlap in the photo, and on pantry each photo's
    vegetation is one connected blob, so connectivity removed every tree.

    Behind the rest of a tree is sky, lawn or other buildings, not this
    wall, so LaMa fills it in the photo itself (source 3), at BG_MAX_SIDE:
    these holes are large, and at full size LaMa grew grey fog and ghost
    crowns into them, while at 384-512 px it kept the sky and lawn clean.
    Returns the photo, the sources and the number of trees removed.
    """
    touched = (src > 0) & occluder
    if trees is None or len(trees) == 0 or not touched.any():
        return img, src, 0
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TREE_GROW_PX + 1,) * 2)
    remove = np.zeros(label.shape, bool)
    n_trees = 0
    for tree in trees:
        if (tree & touched).sum() >= max(100, 0.005 * tree.sum()):   # it hides some wall
            remove |= cv2.dilate(tree.astype(np.uint8), grow) > 0
            n_trees += 1
    remove &= (label == CLASS_IDS["vegetation"]) & (src == 0)
    halo = np.ones((2 * HALO_PX + 1,) * 2, np.uint8)
    mask = (cv2.dilate(remove.astype(np.uint8), halo) > 0) & (src == 0)
    if not mask.any():
        return img, src, n_trees
    src = src.copy()
    src[mask] = 3
    return inpaint(img, mask, "lama", device, max_side=max_side), src, n_trees


def tree_masks(image_paths, photo_shapes, device):
    """Per photo, one bool mask per tree at photo size (semantics.tree_instances)."""
    from urban3r.semantics import release_labelers, tree_instances

    out = []
    for path, (H, W) in zip(image_paths, photo_shapes):
        masks, _ = tree_instances(path, device)
        if masks.shape[1:] != (H, W):
            masks = np.stack([cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                              for m in masks]).astype(bool) if len(masks) else np.zeros((0, H, W), bool)
        out.append(masks)
    release_labelers()
    return out


# =========================================================================
# Main
# =========================================================================
def photo_inputs(image_paths, labels):
    """The photos (HxWx3 float, upright as the 3D models see them) and their 2D
    class maps at photo size, from label_photos() output (prob, scale)."""
    from urban3r.reconstruct import _photo

    out = []
    for path, (prob, _) in zip(image_paths, labels):
        img = np.asarray(_photo(path), dtype=np.float32) / 255
        lab = prob.argmax(axis=-1).astype(np.uint8)
        if lab.shape != img.shape[:2]:
            lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        out.append((img, lab))
    return out


def fill_facade(rec, labels, keep, output_dir, photos=None, cloud=None, trees=None,
                conf_thr=3.0, tol=FACADE_TOL, method="lama", see_through=True, device=None):
    """Tree-free photos and a complete facade. See the module docstring.

    rec, labels, keep: the reconstruction, the fused class maps (not masked
    by keep) and the keep masks, as computed in classify.run().
    photos: per view (photo, 2D class map at photo size), see photo_inputs();
    without it, the model's own images and labels are used (512 px).
    cloud: the classified cloud (xyz Z-up, rgb, cls) from classify.export();
    if given, the complete cloud (classified + filled wall) is written too.
    trees: per view, one mask per tree at photo size (tree_masks()). If
    given, a tree that hides part of the wall is removed whole, not only
    where it hides the wall (remove_whole_trees).
    Writes into output_dir/facade_fill and returns a dict of the results.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(output_dir, "facade_fill")
    os.makedirs(out_dir, exist_ok=True)
    bld = CLASS_IDS["building"]
    times = {}

    # 1. Cameras and the wall plane
    t = time.perf_counter()
    cams, reproj = zip(*(fit_camera(p, c, cf, conf_thr)
                         for p, c, cf in zip(rec.pts3d, rec.cams2world, rec.conf)))
    if photos is None:
        photos = list(zip(rec.imgs, labels))
        crops = [(0.0, 0.0, float(c.W), float(c.H)) for c in cams]
    else:
        crops = [tuple(float(v) for v in c) for c in rec.crops]
    pcams = [c.for_photo(cr, ph.shape[:2]) for c, cr, (ph, _) in zip(cams, crops, photos)]
    wall = fit_wall(rec, labels, keep, cams)
    if wall is None:
        print("      Too few building points for a wall plane; nothing to fill.")
        return None
    model_cell = wall.cell                                  # one model pixel on the wall
    wall.cell = model_cell * float(np.mean([c.f / p.f for c, p in zip(cams, pcams)]))
    times["plane"] = time.perf_counter() - t

    # 2. What each view sees: per model pixel, copied onto the photo, then
    #    looked up for every wall cell
    t = time.perf_counter()
    pix = [pixel_status(cam, wall, dep, lab, cf, conf_thr, tol)
           for cam, dep, lab, cf in zip(cams, rec.depth, labels, rec.conf)]
    wall.set_extent(np.concatenate([X[np.isin(st, COULD_BE_WALL)] for st, X in pix]))
    pst = [grid_to_photo(st, cr, ph.shape[:2], OUT) for (st, _), cr, (ph, _) in zip(pix, crops, photos)]
    pmaps = [cell_coords(wall, ray_plane(pc, wall)[1]) for pc in pcams]
    vmaps = [view_maps(pc, wall) for pc in pcams]
    print(f"      Wall plane: {wall.inlier_frac:.0%} of the building points within "
          f"{PLANE_TOL:.0%} of depth; texture {wall.cols} x {wall.rows} cells "
          f"(1 cell ~ 1 photo pixel); pinhole fit " + ", ".join(f"{e:.1f}" for e in reproj) + " px")

    S = np.stack([sample(p, mx, my, nearest=True, fill=OUT) for p, (mx, my, _) in zip(pst, vmaps)])
    # A clear wall pixel: status WALL on the model grid and building in the
    # photo's own labels, one pixel away from anything else (mixed edges)
    sure_px = [cv2.erode(((p == WALL) & (lab == bld)).astype(np.uint8), K3) > 0
               for p, (_, lab) in zip(pst, photos)]
    sure = np.stack([sample(s, mx, my) for s, (mx, my, _) in zip(sure_px, vmaps)])

    # Where the wall is: seen (WALL) or at least known to be building (FAINT).
    # Where it may be hidden: an occluder or an unsure pixel in some view.
    # Where it is not: some view sees the ground, the sky or past the plane.
    known_wall = sure.any(axis=0)
    faint = (S == FAINT).any(axis=0)
    covered = np.isin(S, (OCCLUDED, UNSURE)).any(axis=0)
    min_cells = max(1, int(NOWALL_MIN_FRAC * wall.rows * wall.cols))
    evidence = remove_small(known_wall | faint, min_cells)
    nowall = remove_small(np.isin(S, NO_WALL).any(axis=0) & ~known_wall, min_cells)
    edges = [roof_edge_cells(lab, p, col, row, wall) for (_, lab), p, (col, row) in zip(photos, pst, pmaps)]
    roofline = fit_roofline(np.concatenate([c for c, _ in edges]), np.concatenate([r for _, r in edges]),
                            tol=max(3.0, wall.rows / 100))
    outline = wall_outline(evidence, covered & ~evidence, k=max(3, wall.rows // 50), roofline=roofline)
    region = outline & ~nowall                     # where the wall should be visible
    print("      Roofline: " + ("fitted to the roof edge seen against the sky" if roofline
                                else "not seen; interpolated from where the wall top is visible"))

    # Softer wall colour: low-confidence building pixels, and the wall seen
    # between the branches of a bare tree
    soft_px, seen_through = [], []
    for (ph, lab), p, (col, row) in zip(photos, pst, pmaps):
        s = (p == FAINT) & (lab == bld)
        st = np.zeros_like(s)
        if see_through:
            st = see_through_wall(ph, lab, p, lookup(region, col, row),
                                  ~lookup(outline, col, row) & (p != OUT))
        seen_through.append(st)
        soft_px.append(cv2.erode((s | st).astype(np.uint8), K3) > 0)
    soft = np.stack([sample(s, mx, my) for s, (mx, my, _) in zip(soft_px, vmaps)])

    colours = [sample(ph.astype(np.float32), mx, my) for (ph, _), (mx, my, _) in zip(photos, vmaps)]
    weights = [dens * (sc + SOFT_WEIGHT * (so & ~sc)) for (_, _, dens), sc, so in zip(vmaps, sure, soft)]
    observed, known = blend(colours, weights)
    fill_cells = region & ~known_wall & (covered | faint)   # the wall no view saw clearly
    times["texture"] = time.perf_counter() - t

    # 3. Inpaint what no view saw, on the wall's bounding box
    t = time.perf_counter()
    r0, r1 = np.flatnonzero(outline.any(axis=1))[[0, -1]]
    c0, c1 = np.flatnonzero(outline.any(axis=0))[[0, -1]]
    box = (slice(r0, r1 + 1), slice(c0, c1 + 1))
    texture = np.where(known[..., None], observed, 0).astype(np.float32)
    texture[box] = inpaint(texture[box], ~known[box], method, device)
    times["inpaint"] = time.perf_counter() - t
    n_out = outline.sum()
    print(f"      Wall cells: {n_out:,} in the outline; real colour for "
          f"{(outline & known_wall).sum() / n_out:.0%} (clear view) + "
          f"{(outline & known & ~known_wall).sum() / n_out:.0%} (between branches, low confidence); "
          f"{(outline & ~known).sum() / n_out:.0%} inpainted ({method})")

    # 4. Tree-free photos
    t = time.perf_counter()
    treefree, sources = [], []
    for i, ((ph, lab), p, flab, cr, (col, row)) in enumerate(zip(photos, pst, labels, crops, pmaps)):
        fused_up = grid_to_photo(flab, cr, ph.shape[:2], 255)
        occl = np.isin(lab, OCCLUDER_CLASSES) | np.isin(fused_up, OCCLUDER_CLASSES)
        img2, src = treefree_view(ph, occl, p, col, row, region, texture, known)
        img2, src, n_trees = remove_whole_trees(img2, src, lab, occl,
                                                None if trees is None else trees[i], device)
        treefree.append(img2)
        sources.append(src)
        print(f"      View {i}: replaced {(src > 0).mean():.1%} of the photo "
              f"(wall: {(src == 1).mean():.1%} real colour, {(src == 2).mean():.1%} inpainted; "
              f"rest of {n_trees} tree(s) hiding the wall: {(src == 3).mean():.1%})")
    times["render"] = time.perf_counter() - t

    # 5. New wall points where no view saw the wall clearly, at the model's
    #    point density (one point per model pixel on the wall)
    stride = max(1, int(round(model_cell / wall.cell)))
    on_grid = np.zeros_like(fill_cells)
    on_grid[::stride, ::stride] = True
    pts = fill_cells & on_grid
    smooth = cv2.blur(texture, (stride, stride)) if stride > 1 else texture
    fill_xyz = wall.points()[pts]
    fill_rgb = smooth[pts].clip(0, 1)
    fill_src = np.where(known[pts], 1, 2).astype(np.uint8)

    result = {"wall": wall, "cams": cams, "pcams": pcams, "photos": photos,
              "status": [p[0] for p in pix], "photo_status": pst, "maps": pmaps,
              "cell_status": S, "observed": observed, "known": known, "known_wall": known_wall,
              "seen_through": seen_through, "texture": texture, "outline": outline,
              "region": region, "fill_cells": fill_cells, "treefree": treefree,
              "sources": sources, "fill_xyz": fill_xyz, "fill_rgb": fill_rgb,
              "fill_src": fill_src, "times": times, "out_dir": out_dir}

    t = time.perf_counter()
    save_images(result, out_dir)
    # The straight-on wall and where it sits in the world frame: for
    # evaluate_inpainting(), and to texture the wall in other clouds later
    np.savez_compressed(os.path.join(out_dir, "wall_texture.npz"),
                        observed=(observed.clip(0, 1) * 255).round().astype(np.uint8),
                        texture=(texture.clip(0, 1) * 255).round().astype(np.uint8),
                        known=known, known_wall=known_wall, outline=outline, region=region,
                        origin=wall.o, ex=wall.ex, ey=wall.ey, normal=wall.n, d=wall.d,
                        cell=wall.cell)
    if cloud is not None:
        result["complete"] = save_complete_cloud(out_dir, cloud, fill_xyz, fill_rgb, fill_src)
    stats = {
        "plane": {"normal": np.round(wall.n, 5).tolist(), "d": round(wall.d, 5),
                  "inlier_frac": round(wall.inlier_frac, 4), "cell": wall.cell,
                  "texture_cols": wall.cols, "texture_rows": wall.rows},
        "pinhole_reproj_px": [round(e, 3) for e in reproj],
        "cells": {"outline": int(n_out), "clear_view": int((outline & known_wall).sum()),
                  "soft_view": int((outline & known & ~known_wall).sum()),
                  "inpainted": int((outline & ~known).sum())},
        "points": {"filled": int(len(fill_xyz)), "real_colour": int((fill_src == 1).sum()),
                   "inpainted": int((fill_src == 2).sum())},
        "views": [{"replaced": float((s > 0).mean()), "real": float((s == 1).mean()),
                   "inpainted": float((s == 2).mean()), "rest_of_trees": float((s == 3).mean())}
                  for s in sources],
        "params": {"tol": tol, "plane_tol": PLANE_TOL, "conf_thr": conf_thr, "method": method,
                   "see_through": see_through, "whole_trees": trees is not None,
                   "halo_px": HALO_PX, "soft_weight": SOFT_WEIGHT, "lama_max_side": LAMA_MAX_SIDE,
                   "tree_grow_px": TREE_GROW_PX, "bg_max_side": BG_MAX_SIDE},
    }
    with open(os.path.join(out_dir, "facade_fill.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    times["save"] = time.perf_counter() - t
    print("      Facade fill timing (s): " + ", ".join(f"{k} {v:.1f}" for k, v in times.items()))
    return result


# =========================================================================
# Output
# =========================================================================
def save_rgb(path, img):
    cv2.imwrite(path, cv2.cvtColor((np.clip(img, 0, 1) * 255).round().astype(np.uint8),
                                   cv2.COLOR_RGB2BGR))


def tint(img, colors, ids, strength=0.55, skip=None):
    """Blend a colour per pixel (colors[ids]) over img, except where ids == skip."""
    out = img.astype(np.float32).copy()
    m = np.ones(ids.shape, bool) if skip is None else ids != skip
    out[m] = (1 - strength) * img[m] + strength * colors[ids[m]]
    return out


def save_images(res, out_dir):
    """Tree-free photos, the wall textures and an overview figure."""
    for i, (tf, src) in enumerate(zip(res["treefree"], res["sources"])):
        save_rgb(os.path.join(out_dir, f"treefree_view{i}.png"), tf)
        save_rgb(os.path.join(out_dir, f"treefree_view{i}_sources.png"),
                 tint(tf, SOURCE_COLORS, src, skip=0))
    obs = np.where(res["known"][..., None], res["observed"], np.array([0.85, 0, 0], np.float32))
    cell_src = np.where(res["known"], 1, 2).astype(np.uint8)
    cell_src[~res["outline"]] = 0
    tex_src = tint(res["texture"], SOURCE_COLORS, cell_src, strength=0.35, skip=0)
    save_rgb(os.path.join(out_dir, "wall_texture_observed.png"), obs)
    save_rgb(os.path.join(out_dir, "wall_texture_filled.png"), res["texture"])
    save_rgb(os.path.join(out_dir, "wall_texture_sources.png"), tex_src)

    photos = [ph for ph, _ in res["photos"]]
    n = len(photos)
    fig, axes = plt.subplots(n + 1, 3, figsize=(18, 4.3 * (n + 1)), squeeze=False)
    for i in range(n):
        status_img = tint(photos[i], STATUS_COLORS, res["photo_status"][i], strength=0.6)
        reg = lookup(res["region"], *res["maps"][i]).astype(np.uint8)
        edge = cv2.dilate(reg - cv2.erode(reg, K3), K3) > 0
        status_img[edge] = 1.0                                      # wall region edge
        panels = ((photos[i], f"View {i}: input"),
                  (status_img, f"View {i}: what each ray meets at the wall (white: wall region)"),
                  (res["treefree"][i], f"View {i}: tree-free"))
        for ax, (im, title) in zip(axes[i], panels):
            ax.imshow(np.clip(im, 0, 1))
            ax.set_title(title)
            ax.axis("off")
    for ax, (im, title) in zip(axes[n], (
            (obs, "Wall texture: real colours (red = no view saw it)"),
            (tex_src, "Completed: blue = real colour, orange = inpainted"),
            (res["texture"], "Completed wall texture"))):
        ax.imshow(np.clip(im, 0, 1))
        ax.set_title(title)
        ax.axis("off")
    handles = [Patch(color=STATUS_COLORS[s], label=STATUS_NAMES[s]) for s in STATUS_NAMES if s]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(out_dir, "facade_fill_overview.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


def save_complete_cloud(out_dir, cloud, fill_xyz, fill_rgb, fill_src, las_scale=1e-6):
    """Classified cloud + filled wall points, with a per-point source flag."""
    from urban3r.classify import to_z_up   # imported here: classify imports this module

    xyz0, rgb0, cls0 = cloud
    xyz = np.concatenate([xyz0, to_z_up(fill_xyz)])
    rgb = np.concatenate([rgb0, fill_rgb]).clip(0, 1)
    cls = np.concatenate([cls0, np.full(len(fill_xyz), CLASS_IDS["building"], np.uint8)])
    src = np.concatenate([np.zeros(len(xyz0), np.uint8), fill_src])

    for name, colors in (("rgb", rgb), ("by_class", CLASS_COLORS[cls]),
                         ("by_source", SOURCE_COLORS[src])):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(os.path.join(out_dir, f"complete_{name}.ply"), pcd)

    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets = xyz.min(axis=0)
    header.scales = np.array([las_scale] * 3)
    header.add_extra_dim(laspy.ExtraBytesParams(
        name="source", type=np.uint8, description="0 observed 1 real colour 2 LaMa"))
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.red, las.green, las.blue = ((rgb * 65535).astype(np.uint16)[:, k] for k in range(3))
    las.classification = cls
    las.source = src
    las.write(os.path.join(out_dir, "complete.las"))

    counts = np.bincount(cls, minlength=len(CLASS_NAMES))
    print(f"      Complete cloud: {len(xyz):,} points, {len(fill_xyz):,} of them new wall "
          f"({(fill_src == 1).sum():,} real colour, {(fill_src == 2).sum():,} inpainted); "
          + ", ".join(f"{CLASS_NAMES[c]} {counts[c]:,}" for c in CLASS_NAMES if c))
    return xyz, rgb, cls, src


# =========================================================================
# Evaluation: how well is hidden wall recovered?
# =========================================================================
EVAL_METHODS = (
    ("lama", "lama", LAMA_MAX_SIDE),     # the default: big-lama at the texture's size
    ("lama_1024", "lama", 1024),         # big-lama at <= 1024 px, fill upsampled
    ("telea", "telea", LAMA_MAX_SIDE),   # classic diffusion fill, as a baseline
)


def evaluate_inpainting(observed, known, outline, out_dir, methods=EVAL_METHODS, trials=8,
                        min_frac=0.05, seed=0, device=None):
    """Hide wall that IS seen, inpaint it, and compare with the real colours.

    The test holes are the real holes (wall that no view saw: the occluders'
    shapes on the wall), shifted by a random offset onto wall that is seen,
    so they have realistic sizes and shapes. Every method gets the same
    input: the real texture minus the test hole and minus the real holes.
    Scores are on the test-hole cells only: MAE (0-255 per channel) and
    PSNR (dB). Writes inpaint_eval.json and inpaint_eval.png to out_dir.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    r0, r1 = np.flatnonzero(outline.any(axis=1))[[0, -1]]
    c0, c1 = np.flatnonzero(outline.any(axis=0))[[0, -1]]
    box = (slice(r0, r1 + 1), slice(c0, c1 + 1))
    tex, kn = observed[box].astype(np.float32), known[box]   # as fill_facade sees it
    hole = outline[box] & ~kn
    wall_seen = outline[box] & kn                            # where test holes may go
    H, W = kn.shape
    scores = {name: [] for name, _, _ in methods}
    example = None
    for _ in range(50 * trials):
        if len(scores[methods[0][0]]) == trials:
            break
        dy, dx = int(rng.integers(-H // 4, H // 4 + 1)), int(rng.integers(-W // 3, W // 3 + 1))
        test = np.zeros_like(hole)
        test[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] = \
            hole[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]
        test &= wall_seen
        if test.sum() < min_frac * wall_seen.sum():
            continue
        mask = ~kn | test
        inp = np.where(mask[..., None], 0, tex).astype(np.float32)
        outs = {}
        for name, method, side in methods:
            out = inpaint(inp, mask, method, device, max_side=side)
            err = (out[test] - tex[test]) * 255
            mse = float(np.mean(err ** 2))
            scores[name].append({"mae": float(np.abs(err).mean()),
                                 "psnr": float(10 * np.log10(255 ** 2 / max(mse, 1e-9)))})
            outs[name] = out
        if example is None:
            example = (inp, test, outs)

    summary = {name: {"mae": float(np.mean([s["mae"] for s in v])),
                      "psnr": float(np.mean([s["psnr"] for s in v])),
                      "psnr_std": float(np.std([s["psnr"] for s in v])), "trials": len(v)}
               for name, v in scores.items() if v}
    with open(os.path.join(out_dir, "inpaint_eval.json"), "w") as fh:
        json.dump({"summary": summary, "trials": scores}, fh, indent=2)

    if example is not None:
        inp, test, outs = example
        shown = np.where(test[..., None], np.array([0.85, 0, 0], np.float32), inp)
        panels = [(tex, "Real wall (seen)"), (shown, "Input: red = hidden for the test")]
        panels += [(o, f"{n}: PSNR {summary[n]['psnr']:.1f} dB (mean of {summary[n]['trials']})")
                   for n, o in outs.items()]
        fig, axes = plt.subplots(len(panels), 1, figsize=(14, 3.2 * len(panels)))
        for ax, (im, title) in zip(axes, panels):
            ax.imshow(np.clip(im, 0, 1))
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "inpaint_eval.png"), dpi=90)
        plt.close(fig)
    return summary


if __name__ == "__main__":
    # Evaluate the inpainting of a finished run:
    #   python -m urban3r.facade_fill my_3d_output/facade_pantry_must3r
    import argparse

    ap = argparse.ArgumentParser(description="Score inpainting methods on hidden real wall")
    ap.add_argument("output_dir", help="a classify.py --fill-facade output folder")
    ap.add_argument("--trials", type=int, default=8)
    args, _ = ap.parse_known_args()
    folder = os.path.join(args.output_dir, "facade_fill")
    z = np.load(os.path.join(folder, "wall_texture.npz"))
    res = evaluate_inpainting(z["observed"].astype(np.float32) / 255, z["known"], z["outline"],
                              folder, trials=args.trials)
    for name, s in res.items():
        print(f"{name:>14}: MAE {s['mae']:5.1f} / 255, PSNR {s['psnr']:5.2f} dB "
              f"(+- {s['psnr_std']:.2f}, {s['trials']} trials)")


# ==================================================================================================
# PART 5 / 5 · Final cloud: tree-free run aligned and merged
# Source: c:\Users\krh0381\dust3r\urban3r\final_cloud.py
# ==================================================================================================

"""
Final 3D point cloud: the original photos for the street and the trees, the
tree-free photos for the facade that the trees hide.

facade_fill.py makes a tree-free version of every photo, in which the wall
behind the trees is filled from one shared straight-on texture, so the
tree-free photos agree with each other like photos of a real wall. This
module reconstructs them in 3D as well, so the hidden facade gets its
geometry from the 3D model seeing it from two views, as for the rest of the
scene:

  1. Reconstruct the tree-free photos (same backend, same crop). mode
     "separate" reconstructs the tree-free pair alone; "joint" puts the
     originals and the tree-free photos into one run. Separate is the
     default: two photos from one spot that disagree (tree here, wall
     there) are not something MUSt3R was trained on (see compare_modes).
  2. Bring that reconstruction into the frame of the original one. Outside
     the filled areas the tree-free photos are pixel-identical to the
     originals, so every unchanged, confident pixel is a pair of 3D points
     that must coincide. A similarity transform (scale, rotation,
     translation: the models' scale is arbitrary) is fitted to the pairs
     on the visible wall (Umeyama, with the worst 20% trimmed, three
     times). Only the wall, because the two runs differ slightly beyond a
     similarity (pantry: fitted to all pairs, the wall is off by 1.2% of
     depth and the road by 3-4%; fitted to the wall, the wall is off by
     0.8%, as much as two views of one run disagree), and the new facade
     must continue the observed wall without a step.
  3. The filled wall of the tree-free views becomes building points,
     coloured from the tree-free photos: confident, not smeared across a
     depth jump, and not absurdly far from the wall plane (a guard against
     outliers, PLANE_CHECK), then a statistical outlier removal.
  4. Final cloud = the classified cloud of the original photos (road,
     building, vegetation) + these facade points, with a source flag:
     0 observed in the original photos, 1 facade from the tree-free photos
     with real wall colour, 2 facade from the tree-free photos with
     inpainted colour.

Usage (from the repo root):
  python -m urban3r.classify --fill-facade     # steps 5 and 6: tree-free photos, final cloud
"""
import json
import os
import time

import cv2
import laspy
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

from urban3r.reconstruct import reconstruct
from urban3r.semantics import CLASS_COLORS, CLASS_IDS, CLASS_NAMES

PLANE_CHECK = 0.10        # facade points farther than 10% of depth from the wall plane are outliers
MIN_WALL_PAIRS = 2000     # fewer unchanged wall pixels than this: align on all unchanged pixels
EDGE_PX, EDGE_REL = 2, 0.1   # smeared pixels at depth jumps, as in classify.classify_points
FILL_SHARE = 0.5          # a model pixel is filled wall if >= 50% of its photo pixels are

SOURCE_NAMES = {0: "observed in the original photos",
                1: "facade from the tree-free photos, real wall colour",
                2: "facade from the tree-free photos, inpainted colour"}
SOURCE_COLORS = np.array([[0.55, 0.55, 0.55], [0.10, 0.60, 1.00], [1.00, 0.45, 0.00]])


# =========================================================================
# Geometry helpers
# =========================================================================
def photo_to_grid(mask, crop, grid_hw):
    """Share of True photo pixels inside every model pixel (area average over
    the model's crop of the photo, as semantics.to_grid does for labels)."""
    x0, y0, x1, y1 = (int(round(float(v))) for v in crop)
    H, W = grid_hw
    return cv2.resize(np.ascontiguousarray(mask[y0:y1, x0:x1], dtype=np.float32), (W, H),
                      interpolation=cv2.INTER_AREA)


def umeyama(A, B, w):
    """Similarity (s, R, t) minimising sum_i w_i |B_i - (s R A_i + t)|^2 (Umeyama 1991)."""
    w = w / w.sum()
    mu_a, mu_b = w @ A, w @ B
    a, b = A - mu_a, B - mu_b
    U, S, Vt = np.linalg.svd((b * w[:, None]).T @ a)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (w * (a ** 2).sum(axis=1)).sum())
    return s, R, mu_b - s * R @ mu_a


def align_similarity(A, B, depth, rounds=3, keep=0.8):
    """Robust similarity from A (tree-free run) to B (original run).

    Errors are relative to depth (weights 1/depth^2), as the models' errors
    grow with distance. Each round drops the worst 1 - keep of the pairs and
    refits. Returns s, R, t and every pair's error / depth.
    """
    w = 1.0 / np.maximum(depth, 1e-6) ** 2
    use = np.ones(len(A), bool)
    for _ in range(rounds + 1):
        s, R, t = umeyama(A[use], B[use], w[use])
        rel = np.linalg.norm(B - (s * A @ R.T + t), axis=1) / depth
        use = rel <= np.quantile(rel, keep)
    return s, R, t, rel


def depth_in_camera(P, c2w):
    """z of world points P (..., 3) in the camera c2w (4x4)."""
    return ((P - c2w[:3, 3]) @ c2w[:3, :3])[..., 2]


# =========================================================================
# Main
# =========================================================================
def build_final_cloud(result, mode="separate", conf_thr=3.0, device=None, save=True):
    """Final cloud from a classify.run(..., fill_facade=True) result. See the module docstring.

    Writes into output_dir/final_cloud (unless save=False) and returns a dict
    with the facade points, the final cloud and the quality numbers.
    """
    from urban3r.classify import depth_edges, to_z_up   # classify imports this module lazily

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rec, facade = result["rec"], result["facade"]
    n = len(rec.imgs)
    wall = facade["wall"]
    paths = [os.path.join(facade["out_dir"], f"treefree_view{i}.png") for i in range(n)]
    times = {}

    # 1. Reconstruct the tree-free photos
    t = time.perf_counter()
    if mode == "separate":
        rec_tf = reconstruct(result["backend"], paths, device, result.get("image_size", 512))
        tf = list(range(n))
    elif mode == "joint":
        rec_tf = reconstruct(result["backend"], list(result["image_paths"]) + paths, device,
                             result.get("image_size", 512))
        tf = list(range(n, 2 * n))
    else:
        raise ValueError(f"Unknown mode '{mode}' (use 'separate' or 'joint')")
    for i in range(n):
        assert rec_tf.imgs[tf[i]].shape == rec.imgs[i].shape, "tree-free photo on another grid"
    times["reconstruct"] = time.perf_counter() - t

    # 2. Similarity into the original frame, from the unchanged wall pixels
    t = time.perf_counter()
    srcs = facade["sources"]
    changed = [photo_to_grid(s > 0, c, rec.imgs[i].shape[:2]) for i, (s, c) in enumerate(zip(srcs, rec.crops))]
    pairs = [(ch == 0) & (rec.conf[i] >= conf_thr) & (rec_tf.conf[tf[i]] >= conf_thr)
             for i, ch in enumerate(changed)]
    on_wall = [m & (lab == CLASS_IDS["building"]) for m, lab in zip(pairs, result["labels3d"])]
    if sum(m.sum() for m in on_wall) >= MIN_WALL_PAIRS:
        fit_on, fit_name = on_wall, "unchanged wall pixels"
    else:
        fit_on, fit_name = pairs, "unchanged pixels (too little wall)"
    A = np.concatenate([rec_tf.pts3d[tf[i]][m] for i, m in enumerate(fit_on)]).astype(np.float64)
    B = np.concatenate([rec.pts3d[i][m] for i, m in enumerate(fit_on)]).astype(np.float64)
    Z = np.concatenate([rec.depth[i][m] for i, m in enumerate(fit_on)]).astype(np.float64)
    s, R, tvec, rel = align_similarity(A, B, Z)
    times["align"] = time.perf_counter() - t
    print(f"      Aligned the tree-free reconstruction ({mode}) on {len(A):,} {fit_name}: "
          f"scale {s:.3f}, median error {np.median(rel):.2%} of depth (90%: {np.quantile(rel, 0.9):.2%})")

    # 3. The filled wall of every tree-free view
    t = time.perf_counter()
    pts, cols, flags, per_view = [], [], [], []
    for i in range(n):
        j = tf[i]
        hw = rec.imgs[i].shape[:2]         # per view: DUSt3R crops photos of other aspect differently
        wall_share = photo_to_grid(np.isin(srcs[i], (1, 2)), rec.crops[i], hw)
        real_share = photo_to_grid(srcs[i] == 1, rec.crops[i], hw)
        P = s * rec_tf.pts3d[j].astype(np.float64) @ R.T + tvec
        filled = wall_share >= FILL_SHARE
        sure = filled & (rec_tf.conf[j] >= conf_thr)
        clean = sure & ~depth_edges(rec_tf.depth[j], EDGE_PX, EDGE_REL)
        z = depth_in_camera(P, rec.cams2world[i])
        off = np.abs(P @ wall.n + wall.d) / np.maximum(z, 1e-6)
        ok = clean & (off <= PLANE_CHECK) & (z > 0)
        pts.append(P[ok])
        cols.append(rec_tf.imgs[j][ok])
        flags.append(np.where(real_share[ok] >= 0.5, 1, 2).astype(np.uint8))
        per_view.append({"filled_pixels": int(filled.sum()), "confident": int(sure.sum()),
                         "not_smeared": int(clean.sum()), "kept": int(ok.sum()),
                         "wall_offset_median": float(np.median(off[clean])) if clean.any() else None,
                         "wall_offset_p90": float(np.quantile(off[clean], 0.9)) if clean.any() else None})
        print(f"      View {i}: {filled.sum():,} filled wall pixels -> {sure.sum():,} confident -> "
              f"{clean.sum():,} not smeared -> {ok.sum():,} within {PLANE_CHECK:.0%} of the wall plane "
              f"(median offset {per_view[-1]['wall_offset_median']:.2%} of depth)")

    # Cross-view agreement of the new facade: distance from each view's points
    # to the nearest point of the other view, relative to depth
    gap = None
    if n >= 2 and len(pts[0]) and len(pts[1]):
        d, _ = cKDTree(pts[1]).query(pts[0], workers=-1)
        gap = float(np.median(d / np.maximum(depth_in_camera(pts[0], rec.cams2world[0]), 1e-6)))

    fill_xyz = to_z_up(np.concatenate(pts))
    fill_rgb = np.concatenate(cols).clip(0, 1)
    fill_src = np.concatenate(flags)
    if len(fill_xyz):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(fill_xyz)
        _, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        fill_xyz, fill_rgb, fill_src = fill_xyz[ind], fill_rgb[ind], fill_src[ind]
    times["facade"] = time.perf_counter() - t

    # 4. Final cloud
    xyz0, rgb0, cls0 = result["xyz"], result["rgb"], result["cls"]
    xyz = np.concatenate([xyz0, fill_xyz])
    rgb = np.concatenate([rgb0, fill_rgb]).clip(0, 1)
    cls = np.concatenate([cls0, np.full(len(fill_xyz), CLASS_IDS["building"], np.uint8)])
    src = np.concatenate([np.zeros(len(xyz0), np.uint8), fill_src])
    stats = {
        "mode": mode,
        "alignment": {"fitted_on": fit_name, "pairs": int(len(A)), "scale": s,
                      "median_error": float(np.median(rel)), "p90_error": float(np.quantile(rel, 0.9))},
        "views": per_view,
        "facade_cross_view_gap_median": gap,
        "points": {"observed": int(len(xyz0)), "new_facade": int(len(fill_xyz)),
                   "new_facade_real_colour": int((fill_src == 1).sum()),
                   "new_facade_inpainted_colour": int((fill_src == 2).sum()),
                   "building_before": int((cls0 == CLASS_IDS["building"]).sum()),
                   "building_after": int((cls == CLASS_IDS["building"]).sum())},
        "params": {"conf_thr": conf_thr, "plane_check": PLANE_CHECK, "edge_px": EDGE_PX,
                   "edge_rel": EDGE_REL, "fill_share": FILL_SHARE},
    }
    print(f"      Final cloud: {len(xyz):,} points; building {stats['points']['building_before']:,} -> "
          f"{stats['points']['building_after']:,} (+{len(fill_xyz):,} facade points from the tree-free "
          f"photos; cross-view gap {gap:.2%} of depth)" if gap is not None else "")

    out = {"xyz": xyz, "rgb": rgb, "cls": cls, "src": src, "fill_xyz": fill_xyz,
           "fill_rgb": fill_rgb, "fill_src": fill_src, "stats": stats, "rec_tf": rec_tf,
           "similarity": (s, R, tvec), "times": times}
    if save:
        out_dir = os.path.join(result["output_dir"], "final_cloud")
        os.makedirs(out_dir, exist_ok=True)
        save_cloud(out_dir, xyz, rgb, cls, src)
        with open(os.path.join(out_dir, "final_cloud.json"), "w") as fh:
            json.dump(stats, fh, indent=2)
        save_figure(os.path.join(out_dir, "final_cloud.png"), xyz0, rgb0, cls0, xyz, rgb, cls, src,
                    wall=(to_z_up(wall.n[None])[0], wall.d))
        out["out_dir"] = out_dir
    return out


def compare_modes(result, conf_thr=3.0, device=None):
    """Both ways of reconstructing the tree-free photos, side by side (not saved)."""
    return {mode: build_final_cloud(result, mode, conf_thr, device, save=False)["stats"]
            for mode in ("separate", "joint")}


# =========================================================================
# Output
# =========================================================================
def save_cloud(out_dir, xyz, rgb, cls, src, las_scale=1e-6):
    """PLY in photo colours / by class / by source, and LAS (class + source)."""
    for name, colors in (("rgb", rgb), ("by_class", CLASS_COLORS[cls]), ("by_source", SOURCE_COLORS[src])):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(os.path.join(out_dir, f"final_{name}.ply"), pcd)

    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets = xyz.min(axis=0)
    header.scales = np.array([las_scale] * 3)
    header.add_extra_dim(laspy.ExtraBytesParams(    # LAS allows 32 bytes; see legend.json
        name="source", type=np.uint8, description="0 obs 1 treefree 2 treefree LaMa"))
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.red, las.green, las.blue = ((rgb * 65535).astype(np.uint16)[:, k] for k in range(3))
    las.classification = cls
    las.source = src
    las.write(os.path.join(out_dir, "final.las"))
    with open(os.path.join(out_dir, "legend.json"), "w") as fh:
        json.dump({"classification": {str(k): v for k, v in CLASS_NAMES.items()},
                   "source": {str(k): v for k, v in SOURCE_NAMES.items()}}, fh, indent=2)


def save_figure(path, xyz0, rgb0, cls0, xyz, rgb, cls, src, wall, max_points=60000, seed=0):
    """Before / after: the building's points seen from the front, the whole
    final cloud from the front, and a side view across the wall plane.

    wall: (n, d) of the wall plane n.X + d = 0 in the cloud's frame.
    """
    rng = np.random.default_rng(seed)
    bld = CLASS_IDS["building"]

    def pick(mask, k=max_points):
        idx = np.flatnonzero(mask)
        return idx if len(idx) <= k else rng.choice(idx, k, replace=False)

    def front(ax, P, C, title):
        order = np.argsort(-P[:, 1])            # far first, so near points are drawn on top
        ax.scatter(P[order, 0], P[order, 2], c=C[order], s=0.6, linewidths=0)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("X")
        ax.set_ylabel("Z (up)")

    fig, axes = plt.subplots(2, 2, figsize=(20, 11))
    i0 = pick(cls0 == bld)
    front(axes[0, 0], xyz0[i0], rgb0[i0], f"Before: building points of the original photos ({(cls0 == bld).sum():,})")
    i1 = pick(cls == bld)
    front(axes[0, 1], xyz[i1], rgb[i1], f"After: + facade from the tree-free photos ({(cls == bld).sum():,})")
    i2 = pick(np.ones(len(xyz), bool))
    front(axes[1, 0], xyz[i2], rgb[i2], f"Final cloud, photo colours ({len(xyz):,} points)")
    # Side view across the wall: distance in front of the wall plane vs height.
    # The cloud's frame is the first camera's, so "above" is slightly tilted;
    # measured from the plane, the wall is a vertical line whatever the tilt.
    ax = axes[1, 1]
    n_w, d_w = wall
    for m, c, lab in (((cls == CLASS_IDS["vegetation"]), "tab:green", "vegetation (original photos)"),
                      ((cls == bld) & (src == 0), "k", "building, original photos"),
                      ((src > 0), "tab:orange", "building, tree-free photos")):
        k = pick(m, 20000)
        ax.scatter(xyz[k] @ n_w + d_w, xyz[k, 2], s=0.5, c=c, label=lab, linewidths=0)
    ax.axvline(0, color="0.5", lw=0.8, ls="--")
    ax.set_title("Side view: the new facade lies on the observed wall, behind the trees")
    ax.set_xlabel("distance in front of the wall plane")
    ax.set_ylabel("Z (up)")
    ax.legend(markerscale=12, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ==================================================================================================
# END
# ==================================================================================================
