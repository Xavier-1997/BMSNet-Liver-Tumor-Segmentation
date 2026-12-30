import argparse, os, random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from datasets.lits import LiTSSliceDataset
from models.bmsnet import BMSNet
from losses import bmsnet_loss


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    intersection = pred_sum = target_sum = 0.0
    for image, target in loader:
        image, target = image.to(device), target.to(device)
        prob = torch.sigmoid(model(image)["logits"])
        pred = (prob > 0.5).float()
        intersection += (pred * target).sum().item()
        pred_sum += pred.sum().item()
        target_sum += target.sum().item()
    dice = (2 * intersection + 1e-6) / (pred_sum + target_sum + 1e-6)
    return dice


def main(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_ds = LiTSSliceDataset(args.data, split="train", val_fraction=args.val_fraction,
                                seed=args.seed, augment=True,
                                min_tumor_pixels=args.min_tumor_pixels)
    val_ds = LiTSSliceDataset(args.data, split="val", val_fraction=args.val_fraction,
                              seed=args.seed, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
    model = BMSNet(base_channels=args.base_channels).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.amp))
    os.makedirs(args.output, exist_ok=True)
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for image, target in pbar:
            image, target = image.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda" and args.amp)):
                outputs = model(image)
                loss, parts = bmsnet_loss(outputs, target,
                    bce_weight=args.bce_weight,
                    boundary_weight=args.boundary_weight,
                    hard_weight=args.hard_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            running += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        val_dice = evaluate(model, val_loader, device)
        avg_loss = running / max(len(train_loader), 1)
        print(f"epoch={epoch} train_loss={avg_loss:.5f} val_dice={val_dice:.5f}")
        state = {"epoch": epoch, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "val_dice": val_dice,
                 "args": vars(args)}
        torch.save(state, os.path.join(args.output, "last.pth"))
        if val_dice > best:
            best = val_dice
            torch.save(state, os.path.join(args.output, "best.pth"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", default="runs/bmsnet")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--min-tumor-pixels", type=int, default=0)
    p.add_argument("--bce-weight", type=float, default=1.0)
    p.add_argument("--boundary-weight", type=float, default=1.0)
    p.add_argument("--hard-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
