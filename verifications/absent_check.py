# absent_check.py <checkpoint>
import sys, torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

ckpt = sys.argv[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"
pol = SmolVLAPolicy.from_pretrained(ckpt).to(dev).eval()
pre, _ = make_pre_post_processors(policy_cfg=pol.config, pretrained_path=ckpt)
print("empty_cameras =", getattr(pol.config, "empty_cameras", "n/a"))

seen = {}
orig = pol.model.embed_prefix
def spy(*a, **k):
    out = orig(*a, **k); seen["len"] = out[0].shape[1]; return out
pol.model.embed_prefix = spy

g = torch.Generator().manual_seed(0)
imgs = {f"camera{i}": torch.rand(3, 256, 256, generator=g) for i in (1, 2, 3)}
def obs(drop=None, black=None):
    o = {f"observation.images.{k}": (torch.zeros_like(v) if k == black else v)
         for k, v in imgs.items() if k != drop}
    o["observation.state"] = torch.zeros(6)
    o["task"] = "Pick up the red block and place it on the green target."
    return o

noise = torch.randn(1, pol.config.chunk_size, pol.config.max_action_dim, generator=g).to(dev)
res = {}
for name, kw in {"full": {}, "omit": {"drop": "camera2"}, "black": {"black": "camera2"}}.items():
    pol.reset()
    with torch.no_grad():
        res[name] = pol.predict_action_chunk(pre(obs(**kw)), noise=noise.clone()).float().cpu()
    print(f"{name:6s} prefix length = {seen['len']}")
print("max|omit-black| =", (res["omit"] - res["black"]).abs().max().item())
print("max|omit-full|  =", (res["omit"] - res["full"]).abs().max().item())