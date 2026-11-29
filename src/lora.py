import math, torch, torch.nn as nn
import torch.nn.utils.parametrize as P

class LoRAParam(nn.Module):
    """Parametrization: weight -> W + scale * B @ A. Works even when a fused kernel reads .weight directly."""
    def __init__(self, d, k, r, scale, device):
        super().__init__()
        self.lora_A = nn.Parameter(torch.empty(r, k, device=device))
        self.lora_B = nn.Parameter(torch.zeros(d, r, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = scale
    def forward(self, W):
        with torch.autocast("cuda", enabled=False):          # keep the update in fp32 so merge matches exactly
            return W + self.scale * (self.lora_B.float() @ self.lora_A.float()).to(W.dtype)

def apply_lora(net, targets, rank, scale=2.0, rank_map=None):
    """targets: last name of Linear layers inside Mamba mixers, e.g. ['in_proj','x_proj'].
    rank_map: optional {full_module_name: rank} for per-layer ranks. Returns {module_name: rank}."""
    found = [(n, m) for n, m in net.backbone.named_modules()
             if isinstance(m, nn.Linear) and ".mixer." in n and n.split(".")[-1] in targets]
    assert found, "no target layers found"
    used = {}
    for n, m in found:
        r = rank_map.get(n, 0) if rank_map else rank
        if r <= 0: continue
        r = min(r, min(m.weight.shape))
        P.register_parametrization(m, "weight", LoRAParam(m.out_features, m.in_features, r, scale, m.weight.device))
        used[n] = r
    return used

def freeze_for_lora(net):
    for n, p in net.named_parameters():
        p.requires_grad = ("lora_" in n) or n.startswith("head.")

def merge_lora(net):
    for m in list(net.modules()):
        if P.is_parametrized(m):
            P.remove_parametrizations(m, "weight", leave_parametrized=True)

def trainable_state(net):
    return {n: p.detach().cpu() for n, p in net.named_parameters() if p.requires_grad}
