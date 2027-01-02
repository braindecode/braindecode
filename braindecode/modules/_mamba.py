# Authors: Jiazhen Hong, Braindecode developers
# PyTorch implementation of the state-spaces/mamba Mamba2 block.
# License: Apache-2.0 (see NOTICE.txt)

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _Mamba2(nn.Module):
    """Mamba-2 block: a selective state space layer over the time axis.

    For ``u`` of shape ``(batch, n_steps, d_model)``:

    1. ``in_proj`` gives the gate ``z``, the convolution input ``xbc`` and the
       raw step size ``dt`` of each head;
    2. a causal depthwise convolution and a SiLU turn ``xbc`` into the input
       ``x`` of the heads and the state projections ``b`` and ``c``;
    3. ``_ssd_scan`` runs the recurrence of each head over the steps,
       ``(batch, n_steps, d_inner)``;
    4. the output is gated by ``z``, RMS-normalised and projected back to
       ``d_model``.

    Parameters
    ----------
    d_model : int
        Width of the input and of the output.
    d_state : int
        State size of each head.
    d_conv : int
        Kernel size of the causal depthwise convolution.
    expand : int
        ``d_inner = expand * d_model``, the total width of the heads.
    head_dim : int
        Width of one head; divides ``d_inner``.
    chunk_size : int
        Steps per chunk of the scan: bounds the size of the quadratic form.
    dt_min, dt_max : float
        The initial step size is log-uniform in ``[dt_min, dt_max]``.
    dt_init_floor : float
        Floor of the initial step size.
    a_init_range : tuple of float
        The initial decay rate ``A`` is uniform in ``a_init_range``.
    norm_eps : float
        Epsilon of the RMS norm that follows the gate.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        head_dim: int,
        *,
        chunk_size: int,
        dt_min: float,
        dt_max: float,
        dt_init_floor: float,
        a_init_range: tuple[float, float],
        norm_eps: float,
    ):
        super().__init__()
        d_inner = expand * d_model
        self.d_inner = d_inner
        self.d_state = d_state
        self.head_dim = head_dim
        self.n_heads = d_inner // head_dim
        self.chunk_size = chunk_size
        # Read by reset_parameters, which the model also calls without arguments
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.dt_init_floor = dt_init_floor
        self.a_init_range = a_init_range

        # Width of the convolved sequence: the input x of the heads, and the
        # projections b and c of the state, shared by all heads
        conv_dim = d_inner + 2 * d_state
        # z | x b c | dt
        self.in_proj = nn.Linear(d_model, d_inner + conv_dim + self.n_heads, bias=False)
        self.conv1d = nn.Conv1d(
            conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1
        )
        # Per head: step size bias, log of the decay rate, skip connection
        self.dt_bias = nn.Parameter(torch.empty(self.n_heads))
        self.A_log = nn.Parameter(torch.empty(self.n_heads))
        self.D = nn.Parameter(torch.empty(self.n_heads))
        self.norm = nn.RMSNorm(d_inner, eps=norm_eps)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw the step sizes, decay rates and skip as the reference Mamba-2."""
        with torch.no_grad():
            # Step sizes log-uniform in [dt_min, dt_max], at least dt_init_floor;
            # dt_bias is their inverse softplus, so that softplus(dt_bias) starts
            # at dt
            log_dt = torch.empty_like(self.dt_bias)
            log_dt.uniform_(math.log(self.dt_min), math.log(self.dt_max))
            dt = log_dt.exp().clamp(min=self.dt_init_floor)
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            # Decay rates A uniform in a_init_range, kept as log(A)
            decay = torch.empty_like(self.A_log).uniform_(*self.a_init_range)
            self.A_log.copy_(decay.log())
            self.D.fill_(1.0)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """``(batch, n_steps, d_model)`` -> ``(batch, n_steps, d_model)``."""
        n_steps = u.shape[1]

        # Gate, convolution input and raw step sizes
        # (batch, n_steps, d_model) -> (batch, n_steps, d_inner),
        # (batch, n_steps, d_inner + 2 * d_state) and (batch, n_steps, n_heads)
        z, xbc, dt = self.in_proj(u).split(
            [self.d_inner, self.d_inner + 2 * self.d_state, self.n_heads], dim=-1
        )
        # Causal depthwise convolution over time: the padding added on the right
        # is cut, so a step sees only the past
        # (batch, n_steps, d_inner + 2 * d_state)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :n_steps].transpose(1, 2))
        # Input of the heads, and the state projections shared by all heads
        # (batch, n_steps, d_inner), 2 x (batch, n_steps, d_state)
        x, b, c = xbc.split([self.d_inner, self.d_state, self.d_state], dim=-1)

        # The scan accumulates decays over many steps: float32 at least
        dtype = torch.promote_types(u.dtype, torch.float32)
        # Positive step sizes, (batch, n_steps, n_heads); negative decay rates,
        # (n_heads,)
        dt = F.softplus(dt.to(dtype) + self.dt_bias.to(dtype))
        a = -self.A_log.to(dtype).exp()
        # Heads of the input: (batch, n_steps, n_heads, head_dim)
        x = x.to(dtype).unflatten(-1, (self.n_heads, self.head_dim))
        y = _ssd_scan(
            x, dt, a, b.to(dtype), c.to(dtype), self.D.to(dtype), self.chunk_size
        )

        # Heads side by side, back in the dtype of the model
        # (batch, n_steps, n_heads, head_dim) -> (batch, n_steps, d_inner)
        y = y.flatten(2).to(u.dtype)
        # Gate, RMS norm, project back
        # (batch, n_steps, d_inner) -> (batch, n_steps, d_model)
        return self.out_proj(self.norm(y * F.silu(z)))


def _ssd_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Selective state space scan of Mamba-2, in chunks of ``chunk_size`` steps.

    For every head, with a state ``h`` of shape ``(head_dim, d_state)``::

        h_t = exp(dt_t * a) * h_{t-1} + dt_t * x_t (outer) b_t
        y_t = h_t @ c_t + d * x_t

    Inside a chunk the recurrence is one matrix product (the quadratic, dual
    form of Mamba-2); the state ``h`` is carried from chunk to chunk by the
    recurrence. No tensor of ``n_steps x n_steps`` is formed.

    Parameters
    ----------
    x : torch.Tensor
        Input of the heads, ``(batch, n_steps, n_heads, head_dim)``.
    dt : torch.Tensor
        Positive step sizes, ``(batch, n_steps, n_heads)``.
    a : torch.Tensor
        Negative decay rates, ``(n_heads,)``.
    b, c : torch.Tensor
        Input and output projections of the state, shared by all heads,
        ``(batch, n_steps, d_state)``.
    d : torch.Tensor
        Skip connection of each head, ``(n_heads,)``.
    chunk_size : int
        Steps per chunk.

    Returns
    -------
    torch.Tensor
        Output of the heads, ``(batch, n_steps, n_heads, head_dim)``.
    """
    batch_size, n_steps, n_heads, head_dim = x.shape
    # State carried between chunks
    # (batch, n_heads, head_dim, d_state)
    state = x.new_zeros(batch_size, n_heads, head_dim, b.shape[-1])

    outputs = []
    for start in range(0, n_steps, chunk_size):
        # The steps of this chunk, n_chunk <= chunk_size of them
        x_chunk = x[:, start : start + chunk_size]
        dt_chunk = dt[:, start : start + chunk_size]
        b_chunk = b[:, start : start + chunk_size]
        c_chunk = c[:, start : start + chunk_size]
        n_chunk = x_chunk.shape[1]

        # Log of the decay accumulated up to each step of the chunk
        # (batch, n_chunk, n_heads) -> (batch, n_heads, n_chunk)
        log_decay = (dt_chunk * a).cumsum(dim=1).transpose(1, 2)

        # Decay from step s to step t >= s; zero for a future step s > t
        # (batch, n_heads, n_chunk, n_chunk), entry [t, s]
        log_between = log_decay[..., :, None] - log_decay[..., None, :]
        future = torch.ones(n_chunk, n_chunk, dtype=torch.bool, device=x.device)
        decay = log_between.masked_fill(future.triu(1), float("-inf")).exp()

        # Weight of the input of step s in the output of step t: decay, c_t . b_s
        # and the step size of s
        # (batch, n_heads, n_chunk, n_chunk)
        cb = torch.matmul(c_chunk, b_chunk.transpose(1, 2))[:, None]
        weight = decay * cb * dt_chunk.transpose(1, 2)[..., None, :]
        # Output from the inputs of the chunk
        # (batch, n_heads, n_chunk, n_chunk) x (batch, n_heads, n_chunk, head_dim)
        # -> (batch, n_chunk, n_heads, head_dim)
        y = torch.matmul(weight, x_chunk.transpose(1, 2)).transpose(1, 2)

        # Output from the state carried in, decayed up to each step
        # (batch, n_chunk, n_heads, head_dim)
        carried = torch.einsum("bhpn,btn->bthp", state, c_chunk)
        y = y + carried * log_decay.transpose(1, 2).exp()[..., None]

        # State at the end of the chunk: the carried state decayed over the
        # chunk, plus the input of each step decayed up to the end
        # (batch, n_chunk, n_heads)
        decay_to_end = (log_decay[..., -1:] - log_decay).exp().transpose(1, 2)
        state = state * log_decay[..., -1].exp()[..., None, None] + torch.einsum(
            "bth,bthp,btn->bhpn", decay_to_end * dt_chunk, x_chunk, b_chunk
        )

        # Skip connection of each head
        outputs.append(y + x_chunk * d[:, None])

    # (batch, n_steps, n_heads, head_dim)
    return torch.cat(outputs, dim=1)
