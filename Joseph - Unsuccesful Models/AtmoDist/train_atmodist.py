import argparse
import os
import pickle
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atmodist_model import AtmoDistEncoder


# Distance classes by lag (hours/frames)
# class 0: 1-2, 1: 3-4, 2: 5-8, 3: 9-16, 4: 17-32, 5: 33-64
CLASS_RANGES = ((1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64))


def lag_to_class(lag: int) -> int:
    for i, (lo, hi) in enumerate(CLASS_RANGES):
        if lo <= lag <= hi:
            return i
    raise ValueError(f"lag {lag} outside CLASS_RANGES")


def class_to_lags(class_id: int):
    lo, hi = CLASS_RANGES[class_id]
    return list(range(lo, hi + 1))


class AtmoDistPairDataset(Dataset):
    """
    Build (field_a, field_b, class_label) pairs from chrono_v1 data.

    Pairs are generated only within the chosen split index set to avoid leakage.
    """

    SPLIT_MAP = {0: "train", 1: "val", 2: "test"}

    def __init__(self, pickle_path: str, split: int = 0, max_pairs_per_anchor: int = 6):
        with open(pickle_path, "rb") as f:
            data = pickle.load(f)

        split_name = self.SPLIT_MAP[split]
        if isinstance(data, dict) and data.get("format") == "chrono_v1":
            split_idx = np.asarray(data["splits"][split_name], dtype=np.int64)
            fields = np.asarray(data["fields"], dtype=np.float32)  # (N,2,H,W)
            self.fields = torch.from_numpy(np.nan_to_num(fields, nan=0.0))
            self.land_mask = torch.from_numpy(np.asarray(data["land_mask"], dtype=bool))
            idx_set = set(int(i) for i in split_idx)
            anchors = split_idx
        elif isinstance(data, dict) and split_name in data:
            # Legacy schema:
            #   data[split_name] has shape (H, W, 2, Nsplit)
            arr = np.asarray(data[split_name], dtype=np.float32)
            if arr.ndim != 4 or arr.shape[2] != 2:
                raise ValueError(
                    f"Unexpected array shape for split {split_name}: {arr.shape}"
                )

            # Convert to (N,2,H,W)
            fields = np.transpose(arr, (3, 2, 0, 1)).astype(np.float32)
            self.fields = torch.from_numpy(np.nan_to_num(fields, nan=0.0))

            # Land mask from first frame/channel NaNs in original orientation
            self.land_mask = torch.from_numpy(np.isnan(arr[:, :, 0, 0]))

            # In this schema, split is already isolated, so anchors are local
            # frame indices [0..Nsplit-1].
            anchors = np.arange(self.fields.shape[0], dtype=np.int64)
            idx_set = set(int(i) for i in anchors)
        elif hasattr(data, '__getitem__'):
            # Integer-indexed schema (list or dict with integer keys 0/1/2):
            #   data[split] has shape (H, W, 2, Nsplit)
            arr = np.asarray(data[split], dtype=np.float32)
            if arr.ndim != 4 or arr.shape[2] != 2:
                raise ValueError(
                    f"Unexpected array shape for split {split}: {arr.shape}"
                )

            # Convert to (N,2,H,W)
            fields = np.transpose(arr, (3, 2, 0, 1)).astype(np.float32)
            self.fields = torch.from_numpy(np.nan_to_num(fields, nan=0.0))

            # Land mask from first frame/channel NaNs in original orientation
            self.land_mask = torch.from_numpy(np.isnan(arr[:, :, 0, 0]))

            anchors = np.arange(self.fields.shape[0], dtype=np.int64)
            idx_set = set(int(i) for i in anchors)
        else:
            raise ValueError(
                "Unsupported pickle format for AtmoDist training. "
                "Expected chrono_v1, dict with train/val/test arrays, or integer-indexed list/dict."
            )

        self.ocean = (~self.land_mask)[None]

        pairs = []

        for a in anchors:
            a = int(a)
            candidates = []
            for cls in range(len(CLASS_RANGES)):
                for lag in class_to_lags(cls):
                    b1 = a + lag
                    b2 = a - lag
                    if b1 in idx_set:
                        candidates.append((a, b1, cls))
                    if b2 in idx_set:
                        candidates.append((a, b2, cls))

            if not candidates:
                continue

            # limit pair explosion while keeping class diversity
            random.shuffle(candidates)
            keep = candidates[:max_pairs_per_anchor]
            pairs.extend(keep)

        if not pairs:
            raise RuntimeError("No valid AtmoDist pairs built; check split and dataset")

        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        a, b, cls = self.pairs[idx]
        xa = self.fields[a].clone()
        xb = self.fields[b].clone()

        # re-zero land for safety
        xa[:, self.land_mask] = 0.0
        xb[:, self.land_mask] = 0.0

        return xa, xb, torch.tensor(cls, dtype=torch.long)


def parse_args():
    p = argparse.ArgumentParser(description="Train AtmoDist-style temporal-distance model")
    p.add_argument("--pickle", default="data_timecond.pickle")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--emb_dim", type=int, default=256)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--save_dir", default="checkpoints_atmodist")
    p.add_argument("--resume", default=None)
    p.add_argument("--max_pairs_per_anchor", type=int, default=6)
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for xa, xb, y in loader:
        xa = xa.to(device)
        xb = xb.to(device)
        y = y.to(device)

        logits = model(xa, xb)
        loss = F.cross_entropy(logits, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += float(loss.item())
        pred = logits.argmax(dim=1)
        total_correct += int((pred == y).sum().item())
        total_count += int(y.numel())

    return total_loss / len(loader), total_correct / max(total_count, 1)


@torch.no_grad()
def val_epoch(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for xa, xb, y in loader:
        xa = xa.to(device)
        xb = xb.to(device)
        y = y.to(device)

        logits = model(xa, xb)
        loss = F.cross_entropy(logits, y)

        total_loss += float(loss.item())
        pred = logits.argmax(dim=1)
        total_correct += int((pred == y).sum().item())
        total_count += int(y.numel())

    return total_loss / len(loader), total_correct / max(total_count, 1)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Device       : {device}")
    print(f"Save dir     : {args.save_dir}")
    print(f"Class ranges : {CLASS_RANGES}")

    train_ds = AtmoDistPairDataset(args.pickle, split=0, max_pairs_per_anchor=args.max_pairs_per_anchor)
    val_ds = AtmoDistPairDataset(args.pickle, split=1, max_pairs_per_anchor=args.max_pairs_per_anchor)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    n_classes = len(CLASS_RANGES)
    model = AtmoDistEncoder(in_ch=2, base_ch=args.base_ch, emb_dim=args.emb_dim, n_classes=n_classes).to(device)
    print(f"Parameters   : {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train pairs  : {len(train_ds)}")
    print(f"Val pairs    : {len(val_ds)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    start_epoch = 0
    best_val = float("inf")
    patience_ctr = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "val_loss" in ckpt:
            best_val = ckpt["val_loss"]
        start_epoch = ckpt.get("epoch", 0)
        print(f"Resumed from epoch {start_epoch}, best_val={best_val:.5f}")

    for epoch in range(start_epoch + 1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, device)
        va_loss, va_acc = val_epoch(model, val_loader, device)

        scheduler.step()
        print(f"Epoch {epoch:4d}/{args.epochs} | train={tr_loss:.5f} acc={tr_acc:.3f} | val={va_loss:.5f} acc={va_acc:.3f}")

        ckpt_data = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "val_loss": va_loss,
            "val_acc": va_acc,
            "class_ranges": CLASS_RANGES,
            "args": vars(args),
        }

        if va_loss < best_val:
            best_val = va_loss
            patience_ctr = 0
            torch.save(ckpt_data, os.path.join(args.save_dir, "best_model_atmodist.pt"))
        else:
            patience_ctr += 1

        if args.patience > 0 and patience_ctr >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    print(f"\nTraining complete. Best val loss: {best_val:.5f}")
    print(f"Best checkpoint : {args.save_dir}/best_model_atmodist.pt")


if __name__ == "__main__":
    main()
