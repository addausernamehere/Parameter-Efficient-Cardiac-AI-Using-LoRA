import sys, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/kaggle/working/src")
from vm_local import videomamba_tiny

def interp_pos_embed(pe, grid_new):
    cls, grid = pe[:, :1], pe[:, 1:]
    g_old = int(round(grid.shape[1] ** 0.5))
    if g_old == grid_new:
        return pe
    grid = grid.reshape(1, g_old, g_old, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid.float(), size=(grid_new, grid_new), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, grid_new * grid_new, -1)
    return torch.cat([cls, grid], 1)

def interp_temporal(te, t_new):
    if te.shape[1] == t_new:
        return te
    te = F.interpolate(te.permute(0, 2, 1).float(), size=t_new, mode="linear", align_corners=False)
    return te.permute(0, 2, 1)

class EFNet(nn.Module):
    """grey clip (B,1,T,H,W), values 0-255 -> EF/100 (B,). Same wrapper for every experiment."""
    def __init__(self, ckpt, stats, num_frames=16, model_res=112, drop_path=0.1, head_bias=0.5575):
        super().__init__()
        self.model_res = model_res
        self.backbone = videomamba_tiny(img_size=model_res, num_frames=num_frames,
                                        num_classes=0, drop_path_rate=drop_path)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
        sd["pos_embed"] = interp_pos_embed(sd["pos_embed"], model_res // 16)
        sd["temporal_pos_embedding"] = interp_temporal(sd["temporal_pos_embedding"], num_frames)
        self.backbone.load_state_dict(sd, strict=True)
        self.head = nn.Linear(192, 1)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.constant_(self.head.bias, head_bias)
        self.register_buffer("mean", torch.tensor(float(stats["mean"])), persistent=False)
        self.register_buffer("std", torch.tensor(float(stats["std"])), persistent=False)

    def prep(self, x):
        x = (x.float() / 255.0 - self.mean) / self.std            # echo (TRAIN) statistics
        B, _, T, H, W = x.shape
        if self.model_res != H:
            x = x.permute(0, 2, 1, 3, 4).reshape(B * T, 1, H, W)
            x = F.interpolate(x, size=(self.model_res,) * 2, mode="bilinear", align_corners=False)
            x = x.reshape(B, T, 1, self.model_res, self.model_res).permute(0, 2, 1, 3, 4)
        return x.expand(-1, 3, -1, -1, -1).contiguous()           # grey -> 3 channels (replicate)

    def forward(self, x):
        return self.head(self.backbone(self.prep(x))).squeeze(-1)

def count_params(m, trainable_only=False):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable_only))
