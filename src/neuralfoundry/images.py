"""Image datasets, train-only augmentation and a small CNN (capabilities C08 and C10, image profile).

The fixture draws coloured circles, squares and triangles at random positions and sizes. Files are written as
real PNGs and read back through the same validated path a user manifest would take:

* manifest CSV `path,label,group`; paths must be relative and stay inside the manifest's folder;
* file magic must be PNG or JPEG, decoded size is capped before full decode, mode becomes RGB;
* every file is hashed: identical bytes under two names in different splits are reported;
* the split is group-aware (all images of a group stay in one role);
* normalisation statistics come from training images only; random flips are applied to training
  batches only, from a per-epoch seeded generator, so validation and inference are deterministic.
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import numpy as np

from .errors import InputInvalid

CLASSES = ["circle", "square", "triangle"]
SIZE = 24
MAX_PIXELS = 4096 * 4096
MAX_IMAGES = 20_000
MAGIC = {b"\x89PNG\r\n\x1a\n": "png", b"\xff\xd8\xff": "jpeg"}


def _draw(shape: str, rng: np.random.Generator, size: int) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.float32)
    img += rng.uniform(0.0, 0.25, size=3)  # tinted background
    yy, xx = np.mgrid[0:size, 0:size]
    r = rng.uniform(size * 0.18, size * 0.32)
    cx, cy = rng.uniform(r + 1, size - r - 1, size=2)
    color = rng.uniform(0.55, 1.0, size=3)
    if shape == "circle":
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    elif shape == "square":
        mask = (np.abs(xx - cx) <= r * 0.85) & (np.abs(yy - cy) <= r * 0.85)
    else:
        top = cy - r
        mask = (yy >= top) & (yy <= cy + r) & (np.abs(xx - cx) <= (yy - top) * 0.6)
    img[mask] = color
    img += rng.normal(0, 0.03, size=img.shape)
    return np.clip(img, 0, 1)


def to_png(arr: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray((arr * 255).round().astype(np.uint8), "RGB").save(buf, format="PNG")
    return buf.getvalue()


def write_shapes_fixture(folder: Path, per_class: int = 80, seed: int = 9, size: int = SIZE,
                         duplicates: int = 2) -> Path:
    """Write PNGs plus manifest.csv. Each image gets its own group except planted duplicates, which are the
    same bytes under a new name and group (the T08.1 trap)."""
    folder = Path(folder)
    (folder / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    n = 0
    for label in CLASSES:
        for _ in range(per_class):
            name = f"img/{label}_{n:04d}.png"
            (folder / name).write_bytes(to_png(_draw(label, rng, size)))
            rows.append([name, label, f"g{n:04d}"])
            n += 1
    for j in range(duplicates):
        src = rows[int(rng.integers(0, len(rows)))]
        name = f"img/copy_{j}.png"
        (folder / name).write_bytes((folder / src[0]).read_bytes())
        rows.append([name, src[1], f"dup{j}"])
    with open(folder / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["path", "label", "group"])
        w.writerows(rows)
    return folder / "manifest.csv"


def load_image(path: Path, size: int = SIZE) -> np.ndarray:
    from PIL import Image

    head = path.read_bytes()[:8]
    if not any(head.startswith(m) for m in MAGIC):
        raise InputInvalid(f"{path.name}: not a PNG or JPEG file")
    try:
        with Image.open(path) as im:
            w, h = im.size  # header only, before decoding pixels
            if w * h > MAX_PIXELS:
                raise InputInvalid(f"{path.name}: {w}x{h} exceeds the {MAX_PIXELS} pixel cap")
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.BILINEAR)
            return np.asarray(im, dtype=np.float32) / 255.0
    except InputInvalid:
        raise
    except Exception as exc:
        raise InputInvalid(f"{path.name}: cannot decode image ({type(exc).__name__})") from exc


def read_manifest(manifest: Path, size: int = SIZE) -> dict:
    """Load a manifest; bad images are collected as diagnostics instead of crashing the whole import."""
    manifest = Path(manifest)
    base = manifest.parent.resolve()
    with open(manifest, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or set(rows[0]) != {"path", "label", "group"}:
        raise InputInvalid("image manifest needs the header: path,label,group")
    if len(rows) > MAX_IMAGES:
        raise InputInvalid(f"more than {MAX_IMAGES} images")
    images, labels, groups, hashes, names, rejected = [], [], [], [], [], []
    for r in rows:
        rel = Path(r["path"])
        full = (base / rel).resolve()
        if rel.is_absolute() or base not in full.parents:
            rejected.append({"path": r["path"], "reason": "path escapes the manifest folder"})
            continue
        if not full.is_file():
            rejected.append({"path": r["path"], "reason": "file not found"})
            continue
        try:
            arr = load_image(full, size)
        except InputInvalid as exc:
            rejected.append({"path": r["path"], "reason": exc.message})
            continue
        images.append(arr)
        labels.append(r["label"])
        groups.append(r["group"])
        hashes.append(hashlib.sha256(full.read_bytes()).hexdigest())
        names.append(r["path"])
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise InputInvalid("need at least two labels")
    return {"X": np.stack(images), "labels": labels, "classes": classes,
            "y": np.array([classes.index(lab) for lab in labels]), "groups": groups, "hashes": hashes,
            "names": names, "rejected": rejected}


def group_split(groups: list[str], seed: int, fractions=(0.6, 0.2, 0.2)) -> np.ndarray:
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    n = len(uniq)
    role_of = {}
    for rank, gi in enumerate(order):
        role_of[uniq[gi]] = "train" if rank < fractions[0] * n else (
            "validation" if rank < (fractions[0] + fractions[1]) * n else "test")
    return np.array([role_of[g] for g in groups], dtype=object)


def duplicate_audit(hashes: list[str], roles: np.ndarray, names: list[str]) -> dict:
    by_hash: dict[str, list[int]] = {}
    for i, h in enumerate(hashes):
        by_hash.setdefault(h, []).append(i)
    dup = [ix for ix in by_hash.values() if len(ix) > 1]
    crossing = [[names[i] + f" ({roles[i]})" for i in ix] for ix in dup if len({roles[i] for i in ix}) > 1]
    return {"identical_files": len(dup), "crossing_roles": crossing,
            "status": "warn" if crossing else "pass"}


def resolve_duplicates(hashes: list[str], roles: np.ndarray) -> np.ndarray:
    """Move every copy of a file into the role of its first occurrence (deterministic repair)."""
    roles = roles.copy()
    first: dict[str, str] = {}
    for i, h in enumerate(hashes):
        if h in first:
            roles[i] = first[h]
        else:
            first[h] = roles[i]
    return roles


def cnn_graph(classes: int, size: int = SIZE) -> dict:
    return {"nodes": [{"id": "x", "op": "Input"},
                      {"id": "conv1", "op": "Conv2d", "in": ["x"], "out_channels": 12, "kernel_size": 3, "padding": 1},
                      {"id": "relu1", "op": "ReLU", "in": ["conv1"]},
                      {"id": "pool1", "op": "MaxPool2d", "in": ["relu1"], "kernel_size": 2},
                      {"id": "conv2", "op": "Conv2d", "in": ["pool1"], "out_channels": 24, "kernel_size": 3,
                       "padding": 1},
                      {"id": "relu2", "op": "ReLU", "in": ["conv2"]},
                      {"id": "pool2", "op": "MaxPool2d", "in": ["relu2"], "kernel_size": 2},
                      {"id": "flat", "op": "Flatten", "in": ["pool2"]},
                      {"id": "fc", "op": "Linear", "in": ["flat"], "out_features": 32},
                      {"id": "relu3", "op": "ReLU", "in": ["fc"]},
                      {"id": "logits", "op": "Linear", "in": ["relu3"], "out_features": classes}],
            "output": "logits", "head": "multiclass", "classes": classes}


def augment(batch, gen):
    """Train-only: random horizontal and vertical flips drawn from the epoch's seeded generator. Flips keep the
    class of these shapes (a triangle flipped upside down is still a triangle)."""
    import torch

    hflip = torch.rand(len(batch), generator=gen) < 0.5
    vflip = torch.rand(len(batch), generator=gen) < 0.5
    out = batch.clone()
    out[hflip] = out[hflip].flip(-1)
    out[vflip] = out[vflip].flip(-2)
    return out


def train_cnn(X: np.ndarray, y: np.ndarray, roles: np.ndarray, classes: int, seed: int, *, epochs: int = 30,
              patience: int = 6, lr: float = 0.004, batch_size: int = 32) -> dict:
    import torch
    from torch import nn

    from .graph import build_module

    tr, va = roles == "train", roles == "validation"
    mean = X[tr].mean(axis=(0, 1, 2))
    std = X[tr].std(axis=(0, 1, 2)) + 1e-6
    norm = {"mean": [float(m) for m in mean], "std": [float(s) for s in std], "fitted_on": "train"}

    def tensor(a):
        return torch.tensor(((a - mean) / std).transpose(0, 3, 1, 2).copy(), dtype=torch.float32)

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    size = X.shape[1]
    module, report = build_module(cnn_graph(classes, size), [3, size, size], seed)
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    xtr, ytr = tensor(X[tr]), torch.tensor(y[tr])
    xva, yva = tensor(X[va]), torch.tensor(y[va])
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        gen = torch.Generator().manual_seed(seed * 1000 + epoch)
        module.train()
        perm = torch.randperm(len(xtr), generator=gen)
        tot = 0.0
        for i in range(0, len(xtr), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(module(augment(xtr[b], gen)), ytr[b])
            if not torch.isfinite(loss):
                raise InputInvalid(f"non-finite CNN loss at epoch {epoch}")
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        module.eval()
        with torch.no_grad():
            out = module(xva)
            vl = float(loss_fn(out, yva))
            vacc = float((out.argmax(1) == yva).float().mean())
        history.append({"epoch": epoch, "train_loss": tot / len(xtr), "val_loss": vl, "val_accuracy": vacc})
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in module.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    module.load_state_dict(best_state)
    module.eval()
    return {"module": module, "report": report, "history": history, "normalization": norm, "tensor": tensor}


def confusion(y: np.ndarray, pred: np.ndarray, k: int) -> list[list[int]]:
    return [[int(np.sum((y == t) & (pred == p))) for p in range(k)] for t in range(k)]


def image_lab(manifest: Path, *, seed: int = 4, epochs: int = 30) -> dict:
    import torch

    from .serving import export_onnx, ort_session

    data = read_manifest(manifest)
    roles = group_split(data["groups"], seed)
    audit = duplicate_audit(data["hashes"], roles, data["names"])
    if audit["crossing_roles"]:
        roles = resolve_duplicates(data["hashes"], roles)
    audit_after = duplicate_audit(data["hashes"], roles, data["names"])
    k = len(data["classes"])
    res = train_cnn(data["X"], data["y"], roles, k, seed, epochs=epochs)
    module = res["module"]
    out = {}
    for role in ("validation", "test"):
        m = roles == role
        with torch.no_grad():
            logits = module(res["tensor"](data["X"][m])).numpy()
        pred = logits.argmax(1)
        out[role] = {"accuracy": float(np.mean(pred == data["y"][m])), "n": int(m.sum()),
                     "confusion": confusion(data["y"][m], pred, k)}
    majority = np.bincount(data["y"][roles == "train"], minlength=k).argmax()
    out["majority_baseline_validation_accuracy"] = float(np.mean(data["y"][roles == "validation"] == majority))
    # export and parity (T16.1, CNN profile)
    size = data["X"].shape[1]
    onnx_bytes = export_onnx(module, [3, size, size], output_name="logits")
    xva = res["tensor"](data["X"][roles == "validation"])
    with torch.no_grad():
        ref = module(xva).numpy()
    sess = ort_session(onnx_bytes)
    got = sess.run(["logits"], {"features": xva.numpy()})[0]
    parity = {"rows": int(len(ref)), "max_abs_logit_diff": float(np.max(np.abs(got - ref))),
              "decision_flips": int(np.sum(got.argmax(1) != ref.argmax(1)))}
    parity["passed"] = parity["max_abs_logit_diff"] <= 1e-4 and parity["decision_flips"] == 0
    # INT8 candidate (C17): static QDQ, calibrated on training images only, judged on validation
    from .quantize import compress

    tr_idx = np.nonzero(roles == "train")[0][:64]
    comp = compress(onnx_bytes, xva.numpy(), data["y"][roles == "validation"], method="static",
                    calib=res["tensor"](data["X"][tr_idx]).numpy(), calib_ids=[int(i) for i in tr_idx])
    comp.pop("_bytes")
    # deterministic augmentation evidence (T08.2)
    g1, g2 = torch.Generator().manual_seed(77), torch.Generator().manual_seed(77)
    sample = torch.tensor(data["X"][:4].transpose(0, 3, 1, 2).copy())
    aug_repeatable = bool(torch.equal(augment(sample, g1), augment(sample, g2)))
    gallery = []
    for c in range(k):
        idx = [i for i in range(len(data["y"])) if data["y"][i] == c][:4]
        gallery += [{"name": data["names"][i], "label": data["classes"][c], "role": str(roles[i])} for i in idx]
    counts = {r: {c: int(np.sum((roles == r) & (data["y"] == i))) for i, c in enumerate(data["classes"])}
              for r in ("train", "validation", "test")}
    return {"images": int(len(data["y"])), "rejected": data["rejected"], "classes": data["classes"],
            "class_counts": counts, "duplicate_audit": audit, "duplicate_audit_after_repair": audit_after,
            "normalization": res["normalization"], "graph": {"params": res["report"]["params"],
                                                             "layers": res["report"]["layers"]},
            "history": res["history"], "metrics": out, "onnx_parity": parity, "compression": comp,
            "augmentation": {"train_only": True, "ops": ["hflip", "vflip"], "repeatable_per_seed": aug_repeatable},
            "gallery": gallery, "_onnx": onnx_bytes}
