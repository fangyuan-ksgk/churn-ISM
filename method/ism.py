import torch

# ========================================================================
# Iterative Sharpness Minimization (ISM)
#          optimize:  1/2 * ( L(theta + v) + L(theta - v) )
#   whilst updating:  v <- rho * normalize( beta_v * v + (1 - beta_v) * sign(v.Hv) * Hv )
#                     Hv ~ ( grad L(theta + v) - grad L(theta - v) ) / 2
# ========================================================================
# - v tracks the top curvature direction of H (power iteration); penalizes curvature along it without
#   a first-order (gradient-norm) term.
# - Symmetric in +-v: there is no perturbation sign to flip.
# Cost: 2 forward/backward passes per step.


class ISM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, beta_v=0.2, **kwargs):
        super().__init__(params, dict(rho=rho, beta_v=beta_v, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        for group in self.param_groups:                       # random v with |v| = rho
            vs = [torch.randn_like(p) for p in group["params"]]
            n = torch.norm(torch.stack([v.norm() for v in vs]))
            for p, v in zip(group["params"], vs):
                self.state[p]["v"] = v * group["rho"] / n

    @torch.no_grad()
    def perturb(self, zero_grad=True):                        # theta -> theta + v
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p]["old_p"] = p.detach().clone(); p.add_(self.state[p]["v"])
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def inner_step(self, zero_grad=True):                     # keep grad at theta + v, move to theta - v
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self.state[p]["g_plus"] = p.grad.clone()
                p.copy_(self.state[p]["old_p"]).sub_(self.state[p]["v"])
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def outer_step(self, zero_grad=True):
        for group in self.param_groups:
            ps = [p for p in group["params"] if p.grad is not None]
            hv = [0.5 * (self.state[p]["g_plus"] - p.grad) for p in ps]
            sign = -1.0 if sum(torch.sum(self.state[p]["v"] * h) for p, h in zip(ps, hv)) < 0 else 1.0
            vc = [group["beta_v"] * self.state[p]["v"] + (1 - group["beta_v"]) * sign * h for p, h in zip(ps, hv)]
            n = torch.norm(torch.stack([v.norm() for v in vc])).clamp(min=1e-12)
            for p, v in zip(ps, vc):
                p.copy_(self.state[p].pop("old_p"))                         # restore theta
                p.grad.add_(self.state[p].pop("g_plus")).mul_(0.5)        # (g+ + g-) / 2
                self.state[p]["v"].copy_(v * group["rho"] / n)
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()


# Example usage:
# opt = ISM(model.parameters(), torch.optim.AdamW, rho=0.05, lr=1e-5)
# opt.perturb();    criterion(model(x), y).backward()      # grad at theta + v
# opt.inner_step(); criterion(model(x), y).backward()      # grad at theta - v
# opt.outer_step()                                         # restore theta, update v, step with the mean gradient
