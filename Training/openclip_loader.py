import torch
import open_clip

# 1. Load your checkpoint
filename = "/home/soldanm/c2134_wekaio/v_logs/synthclip-vitb16-10m/checkpoint_best.pt"
src_ckpt = torch.load(filename, map_location="cpu")
if "state_dict" in src_ckpt:
    src_state = src_ckpt["state_dict"]
elif "model" in src_ckpt:
    src_state = src_ckpt["model"]
else:
    src_state = src_ckpt

# 2. Instantiate open_clip ViT-B/16
model, _, _ = open_clip.create_model_and_transforms(
    "ViT-B-16", pretrained="", device="cpu"
)
dst_state = model.state_dict()

# 3. Key mapping (identity mapping for now, update if needed)
def map_key(key):
    # TODO: Add mapping rules if key names differ
    return key

mapped_state = {}
for k in dst_state.keys():
    src_k = map_key(k)
    if src_k in src_state:
        mapped_state[k] = src_state[src_k]
    else:
        print(f"Missing key: {k}")

# 4. Load mapped state_dict
missing, unexpected = model.load_state_dict(mapped_state, strict=False)
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)

# # 5. (Optional) Save the open_clip-compatible checkpoint
# torch.save(model.state_dict(), "converted_openclip_vitb16.pt")
# print("Saved converted checkpoint to converted_openclip_vitb16.pt")
