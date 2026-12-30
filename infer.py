import argparse
import numpy as np
import nibabel as nib
import torch
from models.bmsnet import BMSNet
from datasets.lits import window_ct


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt.get("args", {})
    model = BMSNet(base_channels=cfg.get("base_channels", 32)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    nii = nib.load(args.image)
    volume = np.asarray(nii.dataobj, dtype=np.float32)
    volume = window_ct(volume, args.center, args.width)
    prediction = np.zeros(volume.shape, dtype=np.uint8)
    with torch.no_grad():
        for z in range(volume.shape[2]):
            x = torch.from_numpy(volume[:, :, z][None, None]).float().to(device)
            prob = torch.sigmoid(model(x)["logits"])[0, 0].cpu().numpy()
            prediction[:, :, z] = (prob >= args.threshold).astype(np.uint8)
    out = nib.Nifti1Image(prediction, nii.affine, nii.header)
    nib.save(out, args.output)
    print(f"Saved tumor mask to: {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--center", type=float, default=50)
    p.add_argument("--width", type=float, default=400)
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
