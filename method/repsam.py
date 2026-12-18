import contextlib
import torch

# =====================================================================
# Representation SAM (RepSAM): perturb activations instead of parameters
#     delta_h = rho * dL/dh / |dL/dh|      (per sample, at each target module's output h)
#     update theta with the parameter gradient taken at h + delta_h
# =====================================================================
# - Pass 1 only backprops to the activations (no dL/dW), so it is cheaper than SAM's first pass.
# - Hooks act only inside capture() / perturb(); any other forward (eval, logging) is untouched.
# - Works with gradient checkpointing (use_reentrant=False): the forward re-run during backward sees the
#   same activations / perturbations. same_dropout replays pass 1's RNG in pass 2 (same dropout masks).
# - For gradient accumulation: one capture / inner_step / perturb cycle per micro-batch.
# flip=True: delta_h -> -delta_h (downhill in representation space).


class RepSAM:
    def __init__(self, target_modules, rho=0.01, flip=False, same_dropout=True):
        self.rho = -rho if flip else rho
        self.same_dropout, self.mode, self.acts, self.deltas, self.rng = same_dropout, None, {}, {}, None
        self.hooks = [m.register_forward_hook(self._hook) for m in target_modules]

    def _hook(self, module, inputs, output):
        if self.mode is None:
            return None
        h = output[0] if isinstance(output, tuple) else output
        if self.mode == "perturb":
            h = h + self.deltas[module] if module in self.deltas else h
        elif self.mode == "capture":
            self.acts[module] = h                        # 'recapture' (checkpoint re-run): same ops, store nothing
        h = h.clone()                                    # downstream in-place ops must not touch the stored h
        return (h, *output[1:]) if isinstance(output, tuple) else h

    @contextlib.contextmanager
    def capture(self):                                   # pass 1: forward inside, then inner_step(loss)
        self.mode, self.acts = "capture", {}
        self.rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all()) if self.same_dropout else None
        try:
            yield
        finally:
            self.mode = None

    def inner_step(self, loss):
        mods = list(self.acts)
        self.mode = "recapture"
        try:
            grads = torch.autograd.grad(loss, [self.acts[m] for m in mods], allow_unused=True)
        finally:
            self.mode, self.acts = None, {}
        with torch.no_grad():
            for m, g in zip(mods, grads):
                if g is not None:
                    g32 = g.float() if g.dtype in (torch.float16, torch.bfloat16) else g
                    n = g32.reshape(g.shape[0], -1).norm(dim=1).clamp(min=1e-12).view(-1, *[1] * (g.ndim - 1))
                    self.deltas[m] = (g32 * (self.rho / n)).to(g.dtype)

    @contextlib.contextmanager
    def perturb(self):                                   # pass 2: forward AND backward inside
        self.mode = "perturb"
        keep = None
        if self.rng is not None:
            keep = (torch.get_rng_state(), torch.cuda.get_rng_state_all())
            torch.set_rng_state(self.rng[0]); torch.cuda.set_rng_state_all(self.rng[1])
        try:
            yield
        finally:
            self.mode, self.deltas, self.rng = None, {}, None
            if keep is not None:
                torch.set_rng_state(keep[0]); torch.cuda.set_rng_state_all(keep[1])


# Example usage (LLM: target = every decoder layer):
# rep = RepSAM(model.model.layers, rho=0.01)
# with rep.capture():
#     loss = criterion(model(x), y)                      # pass 1: records h
# rep.inner_step(loss)                                   # delta_h from dL/dh (no parameter gradients)
# opt.zero_grad()
# with rep.perturb():
#     criterion(model(x), y).backward()                  # pass 2: gradient at h + delta_h
# opt.step()
