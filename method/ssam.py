import torch
from psam import adam_dir

# =====================================================================
# Spectral SAM (SSAM): the SAM ball in Muon's geometry
#     matrices:   eps_W = rho * NS(g_W) ~ rho * U V^T        (g_W = U S V^T; NS = Newton-Schulz, as in Muon)
#     the rest:   eps   = rho / sqrt(n) * Adam direction     (1-D params, embedding / lm_head; n = last dim)
#     update theta with grad L(theta + eps)
# =====================================================================
# - rho is a per-matrix spectral radius (~1e-4 for LLM fine-tuning).
# - Pairs naturally with Muon as the outer optimizer (same norm for ascent and descent).
# flip=True: eps -> -eps (downhill).
# Cost: 2 forward/backward passes per step.


def ns(G, steps=5, eps=1e-7):
    """Newton-Schulz quintic (Muon's coefficients): approximate polar factor U V^T of a 2-D matrix."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + eps)
    tr = G.size(0) > G.size(1)
    X = X.T if tr else X
    for _ in range(steps):                     # per singular value: s <- a s + b s^3 + c s^5, pushes s toward 1
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


class SSAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=1e-4, vector_params=(), flip=False, **kwargs):
        super().__init__(params, dict(rho=rho, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.vec = {id(p) for p in vector_params}             # 2-D params treated as vectors (embedding, lm_head)
        self.sign = -1.0 if flip else 1.0

    @torch.no_grad()
    def inner_step(self, zero_grad=True):
        for group in self.param_groups:
            r = self.sign * group["rho"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.detach().clone()
                if p.ndim == 2 and id(p) not in self.vec:
                    p.add_(r * ns(p.grad.to(torch.promote_types(p.grad.dtype, torch.float32))).to(p.dtype))  # spectral ball
                else:
                    p.add_(adam_dir(self.base_optimizer, p, p.grad), alpha=r / p.shape[-1] ** 0.5)  # l_inf ball
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def outer_step(self, zero_grad=True):
        for group in self.param_groups:
            for p in group["params"]:
                if "old_p" in self.state[p]:
                    p.copy_(self.state[p].pop("old_p"))      # back to theta
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()


# Example usage:
# opt = SSAM(model.parameters(), torch.optim.AdamW, rho=1e-4, vector_params=[emb.weight, head.weight], lr=1e-5)
# criterion(model(x), y).backward(); opt.inner_step()     # eps = rho * NS(grad) per matrix
# criterion(model(x), y).backward(); opt.outer_step()     # base step with the gradient taken at theta + eps
