import torch

# ===================================================
# Sharpness-Aware Minimization (SAM)
#     eps = rho * g / |g|            (g = grad L(theta))
#     update theta with grad L(theta + eps)
# ===================================================
# flip=True: eps = -rho * g/|g|, i.e. perturb downhill (a gradient look-ahead) instead of uphill.
# Cost: 2 forward/backward passes per step.


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, flip=False, **kwargs):
        super().__init__(params, dict(rho=rho, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.sign = -1.0 if flip else 1.0

    @torch.no_grad()
    def inner_step(self, zero_grad=True):
        ps = [p for g in self.param_groups for p in g["params"] if p.grad is not None]
        norm = torch.norm(torch.stack([p.grad.norm() for p in ps]))
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.detach().clone()
                p.add_(p.grad, alpha=self.sign * group["rho"] / (norm.item() + 1e-12))   # theta -> theta + eps
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def outer_step(self, zero_grad=True):
        for group in self.param_groups:
            for p in group["params"]:
                if "old_p" in self.state[p]:
                    p.copy_(self.state[p].pop("old_p"))      # back to theta
        self.base_optimizer.step()                           # step with the gradient taken at theta + eps
        if zero_grad:
            self.zero_grad()


# Example usage:
# opt = SAM(model.parameters(), torch.optim.AdamW, rho=0.05, lr=1e-5)
# criterion(model(x), y).backward(); opt.inner_step()     # perturb
# criterion(model(x), y).backward(); opt.outer_step()     # update with gradient at the perturbed point
