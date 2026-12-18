import torch

# =====================================================================
# Preconditioned SAM (PSAM): perturb along the base optimizer's own (Adam) update direction
#     m' = b1*m + (1-b1)*g ,  v' = b2*v + (1-b2)*g^2                  (Adam moments after this step)
#     eps = rho * m'_hat / (sqrt(v'_hat) + adam_eps)                    (bias-corrected; ~ rho*sign(g) at step 0)
#     update theta with grad L(theta + eps)
# =====================================================================
# - Uphill in Adam's geometry (an l_inf-like ball). rho is per entry: ~1e-6 for LLM fine-tuning.
# - Parameters without Adam moments (e.g. Muon-managed matrices) use rho * sign(g).
# flip=True: eps = -rho * Adam direction, i.e. a look-ahead along Adam's actual next step (preconditioned MSAM).
# Cost: 2 forward/backward passes per step.


@torch.no_grad()
def adam_dir(opt, p, g):
    """Adam's next update direction for p given fresh gradient g; sign(g) if opt keeps no Adam moments for p."""
    for o in (opt, getattr(opt, "adam", None)):               # also looks inside Muon's internal AdamW
        for group in (o.param_groups if o is not None else []):
            if "betas" in group and any(q is p for q in group["params"]):
                (b1, b2), st = group["betas"], o.state.get(p, {})
                t = float(st.get("step", 0.0))
                m = b1 * st["exp_avg"] + (1 - b1) * g if "exp_avg" in st else (1 - b1) * g
                v = b2 * st["exp_avg_sq"] + (1 - b2) * g * g if "exp_avg_sq" in st else (1 - b2) * g * g
                return (m / (1 - b1 ** (t + 1))) / ((v / (1 - b2 ** (t + 1))).sqrt() + group["eps"])
    return g.sign()


class PSAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=1e-6, flip=False, **kwargs):
        super().__init__(params, dict(rho=rho, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.sign = -1.0 if flip else 1.0

    @torch.no_grad()
    def inner_step(self, zero_grad=True):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.detach().clone()
                p.add_(adam_dir(self.base_optimizer, p, p.grad), alpha=self.sign * group["rho"])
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
# opt = PSAM(model.parameters(), torch.optim.AdamW, rho=1e-6, lr=1e-5)
# criterion(model(x), y).backward(); opt.inner_step()     # eps = rho * Adam direction
# criterion(model(x), y).backward(); opt.outer_step()     # AdamW step with the gradient taken at theta + eps
