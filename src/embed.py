"""Step 2: embed every patch with a pretrained ResNet-50 on the GPU -> OUTPUT_DIR/features/<case>.npy [S,16,2048]."""
import os, glob
import numpy as np, torch, torch.nn.functional as F, torchvision
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

OUT = os.environ["OUTPUT_DIR"]; SET = os.environ.get("SET", "")  # "" = random patches, "_lesion" = lesion-focused
DEV = torch.device("cuda")
SIZE, BATCH = 224, 64

net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
net.fc = torch.nn.Identity()
net = net.to(DEV).half().eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


@torch.no_grad()
def embed(patches):
    flat = patches.reshape(-1, *patches.shape[-2:])
    outs = []
    for i in range(0, len(flat), BATCH):
        x = torch.from_numpy(flat[i:i + BATCH]).to(DEV).float().div(255).unsqueeze(1)
        x = F.interpolate(x, size=SIZE, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        outs.append(net(((x - mean) / std).half()).float().cpu())
    return torch.cat(outs).numpy().reshape(*patches.shape[:2], -1)


if __name__ == "__main__":
    os.makedirs(f"{OUT}/features{SET}", exist_ok=True)
    for f in sorted(glob.glob(f"{OUT}/patches{SET}/*.npz")):
        dst = f"{OUT}/features{SET}/{os.path.basename(f)[:-4]}.npy"
        if os.path.exists(dst):
            continue
        np.save(dst, embed(np.load(f)["patches"]).astype(np.float16))
        print(dst, flush=True)
