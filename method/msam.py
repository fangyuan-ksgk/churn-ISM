import torch

# =====================================================================
# Momentum-SAM (MSAM, Becker et al. 2024)
#     eps = -rho * m / |m|           (m = the base optimizer's momentum: Adam exp_avg / SGD momentum_buffer)
#     update theta with grad L(theta + eps)
# =====================================================================
# - -m is the direction of the NEXT update: MSAM looks ahead downhill (like Nesterov), unlike SAM which goes uphill.
#   Becker et al. argue the step overshoots along m, so the loss still rises there.
# - m is already stored -> no extra backward pass: same cost as plain training.
# - First step (no momentum yet): plain gradient.
# flip=True: eps = +rho * m/|m| (uphill, a step back toward past iterates).


class MSAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.2, flip=False, **kwargs):
        super().__init__(params, dict(rho=rho, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.sign = 1.0 if flip else -1.0

    def _m(self, p):
        st = self.base_optimizer.state.get(p, {})
        return st.get("exp_avg", st.get("momentum_buffer"))

    @torch.no_grad()
    def perturb(self):                                        # call BEFORE the forward/backward
        ms = [self._m(p) for g in self.param_groups for p in g["params"]]
        if any(m is None for m in ms):
            return
        norm = torch.norm(torch.stack([m.norm() for m in ms]))
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p]["old_p"] = p.detach().clone()
                p.add_(self._m(p), alpha=self.sign * group["rho"] / (norm.item() + 1e-12))

    @torch.no_grad()
    def step(self, zero_grad=True):
        for group in self.param_groups:
            for p in group["params"]:
                if "old_p" in self.state[p]:
                    p.copy_(self.state[p].pop("old_p"))      # back to theta
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()


# Example usage (1 forward/backward pass per step):
# opt = MSAM(model.parameters(), torch.optim.AdamW, rho=0.2, lr=1e-5)
# opt.perturb()                                            # theta -> theta - rho * m/|m|
# criterion(model(x), y).backward(); opt.step()           # restore theta, update with the look-ahead gradient
