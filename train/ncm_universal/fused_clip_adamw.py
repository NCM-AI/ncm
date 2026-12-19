"""Exact fused gradient-clip + AdamW (Triton) for NCM 1B (torch 2.14.1+cu130).

Drop-in replacement for:
    torch.nn.utils.clip_grad_norm_(params, max_norm)
    torch.optim.AdamW(params, lr=1e-4, betas=(0.9,0.95), eps=1e-8,
                      weight_decay=0.01, fused=True).step()

Math is unchanged:
  total_norm = torch._foreach_norm(grads, 2) -> vector_norm(stack(norms), 2)
               (identical to torch.nn.utils.clip_grad_norm_)
  clip_coef  = clamp(max_norm / (total_norm + 1e-6), max=1.0)   (fp32 CUDA scalar)
  g          = g * clip_coef                                   (in registers only)
  p         -= lr * wd * p
  m          = fma(beta1, m, fma(-beta1, g, g))
  v          = fma(beta2, v, fma(-beta2, g*g, g*g))
  p         -= (lr / bc1) * m / (sqrt(v) / sqrt(bc2) + eps)

The only traffic removed vs baseline is the standalone `_foreach_mul_` pass
(read+write all fp32 grads = 8.24 GB on 1B). Grad buffers are NOT written back.
All params must be contiguous fp32 CUDA and all must receive grads (true for
this trainer: 496 tensors, 1.030B params). Falls back to exact torch baseline
on CPU / non-Triton / unsupported layouts.
"""
import math
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _fused_clip_adamw_kernel(
        p_ptrs, g_ptrs, m_ptrs, v_ptrs,
        tile_tid, tile_off, numels,
        clip_coef_ptr,
        lr, beta1, beta2, weight_decay, eps, bc1, bc2_sqrt,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tid = tl.load(tile_tid + pid)
        base = tl.load(tile_off + pid).to(tl.int64)
        n = tl.load(numels + tid).to(tl.int64)
        p = tl.load(p_ptrs + tid).to(tl.pointer_type(tl.float32))
        g = tl.load(g_ptrs + tid).to(tl.pointer_type(tl.float32))
        m = tl.load(m_ptrs + tid).to(tl.pointer_type(tl.float32))
        v = tl.load(v_ptrs + tid).to(tl.pointer_type(tl.float32))
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        c = tl.load(clip_coef_ptr).to(tl.float32)
        pp = tl.load(p + offs, mask=mask, other=0.0)
        gg = tl.load(g + offs, mask=mask, other=0.0)
        mm = tl.load(m + offs, mask=mask, other=0.0)
        vv = tl.load(v + offs, mask=mask, other=0.0)
        gs = gg * c
        pp = pp - lr * weight_decay * pp
        mm = tl.fma(beta1, mm, tl.fma(-beta1, gs, gs))
        gg2 = gs * gs
        vv = tl.fma(beta2, vv, tl.fma(-beta2, gg2, gg2))
        denom = tl.sqrt(vv) / bc2_sqrt + eps
        pp = pp - (lr / bc1) * mm / denom
        tl.store(p + offs, pp, mask=mask)
        tl.store(m + offs, mm, mask=mask)
        tl.store(v + offs, vv, mask=mask)


def _total_norm_foreach(grads):
    norms = torch._foreach_norm(grads, 2.0)
    return torch.linalg.vector_norm(torch.stack(norms), 2.0)


class FusedClipAdamW:
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.95), eps=1e-8,
                 weight_decay=0.01, max_norm=1.0, block_size=2048,
                 num_warps=4, num_stages=1):
        self._params = list(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_norm = float(max_norm)
        self.block_size = int(block_size)
        self.num_warps = int(num_warps)
        self.num_stages = int(num_stages)
        self.state = {}
        self._mode = None
        self._fallback = None
        self._step = 0
        self._layout_key = None
        self._grad_addrs = None
        self._g_ptrs = None

    def zero_grad(self, set_to_none=True):
        for p in self._params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.detach_()
                    p.grad.zero_()

    def _make_fallback(self):
        try:
            opt = torch.optim.AdamW(self._params, lr=self.lr, betas=(self.beta1, self.beta2),
                                    eps=self.eps, weight_decay=self.weight_decay, fused=True)
        except Exception:
            opt = torch.optim.AdamW(self._params, lr=self.lr, betas=(self.beta1, self.beta2),
                                    eps=self.eps, weight_decay=self.weight_decay)
        return opt

    def _ensure_state(self, active):
        for p in active:
            st = self.state.get(p)
            if st is None:
                st = {
                    "exp_avg": torch.zeros_like(p),
                    "exp_avg_sq": torch.zeros_like(p),
                }
                self.state[p] = st

    def _init_layout(self, active):
        device = active[0].device
        block = self.block_size
        numels = torch.tensor([p.numel() for p in active], dtype=torch.int64)
        ntiles = (numels + block - 1) // block
        starts = torch.cumsum(ntiles, 0) - ntiles
        total_tiles = int(ntiles.sum())
        tid = torch.repeat_interleave(torch.arange(len(active), dtype=torch.int64), ntiles)
        local_tile = torch.arange(total_tiles, dtype=torch.int64) - torch.repeat_interleave(starts, ntiles)
        off = local_tile * block
        self._tile_tid = tid.to(torch.int32).to(device)
        self._tile_off = off.to(torch.int32).to(device)
        self._numels = numels.to(torch.int32).to(device)
        self._p_ptrs = torch.tensor([p.data_ptr() for p in active], dtype=torch.int64, device=device)
        st = [self.state[p] for p in active]
        self._m_ptrs = torch.tensor([s["exp_avg"].data_ptr() for s in st], dtype=torch.int64, device=device)
        self._v_ptrs = torch.tensor([s["exp_avg_sq"].data_ptr() for s in st], dtype=torch.int64, device=device)
        self._total_tiles = total_tiles
        self._grad_addrs = None
        self._g_ptrs = None

    def _refresh_grad_ptrs(self, active):
        addrs = tuple(p.grad.data_ptr() for p in active)
        if addrs == self._grad_addrs and self._g_ptrs is not None:
            return
        device = active[0].device
        # Only normally runs on step 1 (caching allocator reuses grad blocks).
        self._g_ptrs = torch.tensor(list(addrs), dtype=torch.int64, device=device)
        self._grad_addrs = addrs

    @torch.no_grad()
    def step(self, clip_coef=None):
        active = [p for p in self._params if p.grad is not None]
        if not active:
            return None
        if self._mode is None:
            ok = (_HAS_TRITON and active[0].is_cuda and
                  len(active) == len(self._params) and
                  all(p.dtype == torch.float32 and p.is_contiguous() and
                      p.grad.dtype == torch.float32 and p.grad.is_contiguous() for p in active))
            self._mode = "triton" if ok else "fallback"
            if self._mode == "fallback":
                self._fallback = self._make_fallback()
        if self._mode == "fallback":
            if self.max_norm > 0:
                torch.nn.utils.clip_grad_norm_(self._params, self.max_norm)
            return self._fallback.step()

        grads = [p.grad for p in active]
        if clip_coef is None:
            if self.max_norm > 0:
                total_norm = _total_norm_foreach(grads)
                clip_coef = torch.clamp(self.max_norm / (total_norm + 1e-6), max=1.0)
            else:
                clip_coef = torch.ones((), dtype=torch.float32, device=active[0].device)
        else:
            clip_coef = clip_coef.to(device=active[0].device, dtype=torch.float32)

        self._ensure_state(active)
        self._step += 1
        key = (self.block_size, len(active), active[0].device)
        if self._layout_key != key:
            self._init_layout(active)
            self._layout_key = key
        self._refresh_grad_ptrs(active)

        t = self._step
        b1 = torch.tensor(self.beta1, dtype=torch.float32)
        b2 = torch.tensor(self.beta2, dtype=torch.float32)
        ts = torch.tensor(float(t), dtype=torch.float32)
        bc1 = float(1.0 - b1.pow(ts))
        bc2_sqrt = float(torch.sqrt(1.0 - b2.pow(ts)))

        _fused_clip_adamw_kernel[(self._total_tiles,)](
            self._p_ptrs, self._g_ptrs, self._m_ptrs, self._v_ptrs,
            self._tile_tid, self._tile_off, self._numels,
            clip_coef,
            self.lr, self.beta1, self.beta2, self.weight_decay, self.eps,
            bc1, bc2_sqrt,
            BLOCK_SIZE=self.block_size,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        return None


def simulate_fused_clip_adamw_step_cpu(params, grads, state, step,
                                       lr=1e-4, betas=(0.9, 0.95), eps=1e-8,
                                       weight_decay=0.01, max_norm=1.0):
    """Pure-torch CPU reference of the Triton kernel formulas (for free parity tests).

    params: list of fp32 tensors (modified in place)
    grads:  list of fp32 tensors (NOT modified)
    state:  dict tensor -> {'exp_avg':..., 'exp_avg_sq':...} (modified in place)
    """
    b1, b2 = betas
    total_norm = torch.sqrt(sum((g.double() * g.double()).sum() for g in grads))
    total_norm = total_norm.float()
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    bc1 = 1.0 - b1 ** step
    bc2_sqrt = math.sqrt(1.0 - b2 ** step)
    with torch.no_grad():
        for p, g in zip(params, grads):
            st = state[p]
            m, v = st["exp_avg"], st["exp_avg_sq"]
            gs = g * clip_coef
            p.mul_(1.0 - lr * weight_decay)
            m.copy_(b1 * m + (1.0 - b1) * gs)
            v.copy_(b2 * v + (1.0 - b2) * (gs * gs))
            p.addcdiv_(m, torch.sqrt(v) / bc2_sqrt + eps, value=-lr / bc1)
