"""Freeze NVIDIA's published Unitree H1 flat-terrain walking checkpoint as TorchScript (69 observations -> 19 joint actions),
without the simulator (pure torch; the checkpoint's actor is a plain ELU MLP with no observation normaliser).
  legacy : Isaac Lab 2.x checkpoint Isaac-Velocity-Flat-H1-v0 (the walker the live P1 crossing policy was trained with)
  physx  : Isaac Lab 3.0 checkpoint Isaac-Velocity-Flat-H1, PhysX backend
  newton : Isaac Lab 3.0 checkpoint Isaac-Velocity-Flat-H1, Newton MuJoCo-Warp backend
usage: python export_walker.py <legacy|physx|newton> <out.pt> [reference.pt to compare against]"""
import io, sys, urllib.request
import torch

ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac"
URL = {"legacy": f"{ROOT}/5.1/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-H1-v0/checkpoint.pt",
       "physx": f"{ROOT}/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-H1_physx_none_rsl_rl.pt",
       "newton": f"{ROOT}/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-H1_newtonmjwarp_none_rsl_rl.pt"}


class Walker(torch.nn.Module):
    def __init__(self, layers): super().__init__(); self.actor = torch.nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor: return self.actor(x)
    @torch.jit.export
    def reset(self) -> None: pass


def build(sd: dict, prefix: str) -> Walker:
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix) and k.endswith(".weight")})
    layers = []
    for n, i in enumerate(idx):
        w, b = sd[f"{prefix}{i}.weight"], sd[f"{prefix}{i}.bias"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0]); lin.weight.data.copy_(w); lin.bias.data.copy_(b); layers.append(lin)
        if n < len(idx) - 1: layers.append(torch.nn.ELU())
    return Walker(layers)


which, out = sys.argv[1], sys.argv[2]; ref = sys.argv[3] if len(sys.argv) > 3 else None
raw = urllib.request.urlopen(URL[which], timeout=120).read()
ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
sd = ck.get("model_state_dict") or ck.get("actor_state_dict")
prefix = "actor." if "model_state_dict" in ck else "mlp."
norm = [k for k in sd if "normalizer" in k]
print("WALKER", which, URL[which], "| bytes", len(raw), "| top keys", sorted(ck.keys()), "| normaliser keys", norm, flush=True)
assert not norm, f"checkpoint has an observation normaliser {norm}: not handled here"
w = build(sd, prefix).eval(); n_in = w.actor[0].in_features; torch.jit.script(w).save(out)
pol = torch.jit.load(out, map_location="cpu"); x = torch.zeros(1, n_in)
print("WALKER exported", out, "| obs", x.shape[1], "-> actions", tuple(pol(x).shape), flush=True)
if ref:
    r = torch.jit.load(ref, map_location="cpu"); g = torch.Generator().manual_seed(0); X = torch.randn(4096, x.shape[1], generator=g) * 2
    with torch.no_grad(): d = (pol(X) - r(X)).abs().max().item()
    print(f"WALKER compare with {ref}: max |difference| over 4096 random observations = {d:.3g}", "SAME" if d < 1e-5 else "DIFFERENT", flush=True)
