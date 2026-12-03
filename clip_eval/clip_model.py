"""MobileCLIP-S0 wrapper and embedding cache for the offline CLIP-stage evaluation.

Image embeddings mirror the robot code in mattbot_image_detection
(scripts/detect_with_dist_osod.py, clip_classify): tight crop of the OSOD box,
MobileCLIP preprocessing (resize short side to 256, center crop 256), fp16
autocast on GPU, L2 normalization. Options for crop margin, letterbox padding
instead of center crop, and horizontal-flip averaging are added for later tests.
"""
import hashlib
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor, InterpolationMode

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mobileclip  # noqa: E402  (vendored copy in clip_eval/mobileclip)

DEFAULT_CKPT = os.path.join(HERE, "checkpoints", "mobileclip_s0.pt")


class MobileCLIP:
    def __init__(self, ckpt=DEFAULT_CKPT, device=None, fp16=True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fp16 = fp16 and self.device.type == "cuda"
        root = os.path.join(HERE, "mobileclip")
        self.model, _, self.preprocess = mobileclip.create_model_and_transforms(
            "mobileclip_s0", pretrained=ckpt, root_dir=root, device=self.device)
        self.tokenizer = mobileclip.get_tokenizer("mobileclip_s0", root_dir=root)
        self.size = 256
        self.pad_preprocess = Compose([Resize((self.size, self.size), interpolation=InterpolationMode.BILINEAR),
                                       ToTensor()])
        self._text_cache = {}

    # ---------------- text ----------------
    @torch.no_grad()
    def encode_text(self, prompts):
        """L2-normalized text embeddings (N, 512) as float32 numpy, cached per prompt."""
        missing = [p for p in prompts if p not in self._text_cache]
        for i in range(0, len(missing), 256):
            chunk = missing[i:i + 256]
            tok = self.tokenizer(chunk).to(self.device)
            with torch.cuda.amp.autocast(enabled=self.fp16):
                f = self.model.encode_text(tok)
            f = f.float()
            f = f / f.norm(dim=-1, keepdim=True)
            for p, v in zip(chunk, f.cpu().numpy()):
                self._text_cache[p] = v
        return np.stack([self._text_cache[p] for p in prompts]) if prompts else np.zeros((0, 512), np.float32)

    # ---------------- image ----------------
    def _prep(self, crop_rgb, pad):
        img = Image.fromarray(crop_rgb)
        if not pad:
            return self.preprocess(img)
        h, w = crop_rgb.shape[:2]
        s = max(h, w)
        canvas = np.zeros((s, s, 3), np.uint8)  # black letterbox
        y0, x0 = (s - h) // 2, (s - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = crop_rgb
        return self.pad_preprocess(Image.fromarray(canvas))

    @torch.no_grad()
    def encode_crops(self, crops_rgb, pad=False, flip=False, batch=64):
        out = []
        for i in range(0, len(crops_rgb), batch):
            x = torch.stack([self._prep(c, pad) for c in crops_rgb[i:i + batch]]).to(self.device)
            with torch.cuda.amp.autocast(enabled=self.fp16):
                xin = x.half() if self.fp16 else x
                f = self.model.encode_image(xin).float()
                if flip:
                    f = f + self.model.encode_image(torch.flip(xin, dims=[3])).float()
            f = f / f.norm(dim=-1, keepdim=True)
            out.append(f.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def crop_box(img, r, margin=0.0):
    """Crop like the robot (image[y1:y2, x1:x2]); margin adds a fraction of box size per side."""
    x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
    if margin > 0:
        mw, mh = int(round((x2 - x1) * margin)), int(round((y2 - y1) * margin))
        H, W = img.shape[:2]
        x1, y1, x2, y2 = max(0, x1 - mw), max(0, y1 - mh), min(W, x2 + mw), min(H, y2 + mh)
    return img[y1:y2, x1:x2]


def image_embeddings(manifest, model=None, margin=0.0, pad=False, flip=False, fp16=True, cache_dir=None):
    """Return (crop_ids, embeddings) for every manifest row, cached on disk per setting."""
    cache_dir = cache_dir or os.path.join(HERE, "output", "emb_cache")
    os.makedirs(cache_dir, exist_ok=True)
    key = dict(margin=margin, pad=pad, flip=flip, fp16=fp16, n=len(manifest),
               ids=hashlib.md5(",".join(f"{r['crop_id']}:{r['image']}:{r['x1']},{r['y1']},{r['x2']},{r['y2']}"
                                         for r in manifest).encode()).hexdigest())
    tag = hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    path = os.path.join(cache_dir, f"img_{tag}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["ids"], d["emb"]
    model = model or MobileCLIP(fp16=fp16)
    crops, ids, last, img = [], [], None, None
    for r in manifest:
        if r["image"] != last:
            img = cv2.cvtColor(cv2.imread(os.path.join(REPO, r["image"])), cv2.COLOR_BGR2RGB)
            last = r["image"]
        crops.append(np.ascontiguousarray(crop_box(img, r, margin)))
        ids.append(int(r["crop_id"]))
    emb = model.encode_crops(crops, pad=pad, flip=flip)
    np.savez(path, ids=np.array(ids), emb=emb, key=json.dumps(key))
    return np.array(ids), emb
