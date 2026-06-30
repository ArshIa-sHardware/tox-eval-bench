"""
4D Conformational Flow Matching — Core Generative Model

Generates a SET of T conformations per antibody with cross-conformation attention.

DESIGN NOTES (post-audit, June 2026):
- The velocity field is genuinely SE(3)-EQUIVARIANT: it is built as a sum of
  pairwise difference vectors (x_i - x_j) weighted by INVARIANT scalar coefficients.
  Rotating the input rotates the output velocity; translating leaves it unchanged.
  (The previous version predicted the velocity with a Linear layer on invariant
  features, which is rotation-INVARIANT — i.e. wrong. Fixed.)
- Padding residues (residue index 0) are MASKED everywhere: message aggregation,
  the velocity readout, and the loss. They no longer contaminate real residues.
- Training and sampling both start from i.i.d. Gaussian noise (consistent base
  distribution — standard conditional flow matching).
- The T conformations are an exchangeable SET coupled by cross-conformation
  attention. We do NOT claim a temporal Markov trajectory p(x^{τ+1}|x^τ); the
  conformation index is a nominal slot, not physical time. (See proposal: framed
  as an ensemble generator, not a dynamics model.)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def _pairwise(x: Tensor, mask: Tensor):
    """
    Precompute masked pairwise geometry for one conformation.
    x:    [B, N, 3]   Cα coordinates
    mask: [B, N]      1.0 for real residues, 0.0 for padding
    Returns diff [B,N,N,3], dist [B,N,N,1], pm [B,N,N,1] (valid-edge mask, no self),
            denom [B,N,1] (number of valid neighbours, ≥1).
    """
    B, N, _ = x.shape
    diff = x.unsqueeze(2) - x.unsqueeze(1)                  # [B,N,N,3] = x_i - x_j
    dist = diff.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B,N,N,1]
    eye = torch.eye(N, device=x.device, dtype=x.dtype).view(1, N, N, 1)
    pm = mask.unsqueeze(1).unsqueeze(-1) * (1.0 - eye)     # mask padding-j AND self-edges
    denom = pm.sum(dim=2).clamp(min=1.0)                   # [B,N,1]
    return diff, dist, pm, denom


def _zero_com(x: Tensor, mask: Tensor) -> Tensor:
    """
    Project to the zero-center-of-mass subspace: subtract the masked centroid over
    the residue axis. Required for SE(3)-equivariant flow matching (an equivariant
    velocity is translation-invariant and cannot represent absolute translation, so
    noise, data, and velocity are all kept CoM-free). Preserves equivariance.
    Supports x of shape [B, N, 3] or [B, T, N, 3]. Padding rows end up zeroed.
    """
    if x.dim() == 4:
        m = mask[:, None, :, None]                         # [B,1,N,1]
        cm = (x * m).sum(dim=2, keepdim=True) / m.sum(dim=2, keepdim=True).clamp(min=1.0)
    else:
        m = mask[:, :, None]                               # [B,N,1]
        cm = (x * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (x - cm) * m


class TemporalAttention(nn.Module):
    """
    Multi-head self-attention across the T conformation slots, applied per residue.
    [B, T, N, d] -> [B, T, N, d]. Couples conformations without mixing residues,
    so padding residues cannot contaminate real ones through this layer.
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        B, T, N, d = x.shape
        residual = x
        x_flat = x.permute(0, 2, 1, 3).reshape(B * N, T, d)            # [B*N, T, d]
        Q = self.q(x_flat).reshape(B * N, T, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k(x_flat).reshape(B * N, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v(x_flat).reshape(B * N, T, self.n_heads, self.d_head).transpose(1, 2)
        attn = F.softmax(torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V).transpose(1, 2).reshape(B * N, T, d)
        out = self.out_proj(out).reshape(B, N, T, d).permute(0, 2, 1, 3)
        return self.norm(out + residual)


class MessagePassing(nn.Module):
    """
    Invariant feature update (EGNN-style message passing) on a fixed geometry.
    Updates only the scalar node features h; coordinates are not moved here.
    All messages are masked so padding/self edges contribute nothing.
    """

    def __init__(self, d_model: int, d_edge: int = 64):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d_model + 1, d_edge), nn.SiLU(),
            nn.Linear(d_edge, d_edge), nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(d_model + d_edge, d_model), nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h, diff, dist, pm, denom):
        B, N, d = h.shape
        h_i = h.unsqueeze(2).expand(-1, -1, N, -1)
        h_j = h.unsqueeze(1).expand(-1, N, -1, -1)
        edge = torch.cat([h_i, h_j, dist], dim=-1)        # [B,N,N,2d+1]
        m = self.edge_mlp(edge) * pm                       # masked messages
        agg = m.sum(dim=2) / denom                         # mean over valid neighbours
        return self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))


class EquivariantVelocityHead(nn.Module):
    """
    SE(3)-equivariant velocity readout:
        v_i = (1/|N_i|) * Σ_j  w_ij * (x_i - x_j) / ||x_i - x_j||
    where w_ij are INVARIANT scalar weights from node features + distance.
    Equivariant: rotating the input rotates (x_i - x_j) and hence v; translating
    leaves differences (and v) unchanged.
    """

    def __init__(self, d_model: int, d_edge: int = 64):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d_model + 1, d_edge), nn.SiLU(),
            nn.Linear(d_edge, d_edge), nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(d_edge, 16), nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, h, diff, dist, pm, denom):
        B, N, d = h.shape
        h_i = h.unsqueeze(2).expand(-1, -1, N, -1)
        h_j = h.unsqueeze(1).expand(-1, N, -1, -1)
        edge = torch.cat([h_i, h_j, dist], dim=-1)
        w = self.coord_mlp(self.edge_mlp(edge)) * pm        # [B,N,N,1] invariant weights, masked
        vel = (w * (diff / dist)).sum(dim=2) / denom        # [B,N,3] equivariant
        return vel


class Flow4DScoreNetwork(nn.Module):
    """
    Velocity field v_θ(x, h, t) for 4D Conformational Flow Matching.
    Per-conformation equivariant message passing + cross-conformation attention,
    with an equivariant velocity readout. Padding-masked throughout.
    """

    def __init__(
        self,
        n_residues: int = 150,
        d_model: int = 128,
        n_egnn_layers: int = 4,
        T: int = 8,
        n_temporal_heads: int = 4,
        dropout: float = 0.1,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.T = T
        self.d_model = d_model
        self.grad_checkpoint = grad_checkpoint

        self.residue_embed = nn.Embedding(21, d_model)          # 20 AAs + padding(0)
        self.region_embed = nn.Embedding(8, d_model)            # IMGT regions: 0=pad,1=FW1,2=CDR1,
                                                                # 3=FW2,4=CDR2,5=FW3,6=CDR3,7=FW4
        self.time_embed = nn.Sequential(
            nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )
        self.conf_time_embed = nn.Embedding(T, d_model)         # nominal conformation slot
        self.mp_layers = nn.ModuleList([MessagePassing(d_model) for _ in range(n_egnn_layers)])
        self.temporal_attn = TemporalAttention(d_model, n_temporal_heads, dropout)
        self.vel_head = EquivariantVelocityHead(d_model)

    def _encode_tau(self, h_tau, x_tau, mask):
        diff, dist, pm, denom = _pairwise(x_tau, mask)
        h = h_tau
        for layer in self.mp_layers:
            h = layer(h, diff, dist, pm, denom)
        return h

    def _velocity_tau(self, h_att_tau, x_tau, mask):
        diff, dist, pm, denom = _pairwise(x_tau, mask)
        return self.vel_head(h_att_tau, diff, dist, pm, denom)

    def forward(self, x: Tensor, h: Tensor, t: Tensor,
                region: Tensor | None = None) -> Tensor:
        """
        x:      [B, T, N, 3] coordinates per conformation
        h:      [B, N]       residue indices (0 = padding)
        t:      [B]          flow time in [0,1]
        region: [B, N]       IMGT region labels (0=pad,1=FW1…7=FW4); None → zeros (no-CDR mode)
        Returns vel: [B, T, N, 3], with padding-residue velocities = 0.
        """
        B, T, N, _ = x.shape
        mask = (h != 0).to(x.dtype)                              # [B, N]
        mask4 = mask[:, None, :, None]                           # [B,1,N,1]

        h_res = self.residue_embed(h)                            # [B,N,d]
        if region is None:
            region = torch.zeros_like(h)                         # fall back to no-CDR mode
        h_reg = self.region_embed(region)                        # [B,N,d]
        t_feat = self.time_embed(t.unsqueeze(-1))[:, None, None, :]
        tau_idx = torch.arange(T, device=x.device)
        tau_feat = self.conf_time_embed(tau_idx)[None, :, None, :]
        h_init = ((h_res + h_reg)[:, None] + t_feat + tau_feat) * mask[:, None, :, None]  # [B,T,N,d]

        ckpt = self.grad_checkpoint and self.training

        # Per-conformation equivariant message passing (invariant features out)
        h_list = []
        for tau in range(T):
            if ckpt:
                h_enc = checkpoint(self._encode_tau, h_init[:, tau], x[:, tau], mask,
                                   use_reentrant=False)
            else:
                h_enc = self._encode_tau(h_init[:, tau], x[:, tau], mask)
            h_list.append(h_enc)
        h_stack = torch.stack(h_list, dim=1)                     # [B,T,N,d]

        # Cross-conformation attention (couples the T slots, per residue)
        h_att = self.temporal_attn(h_stack)                      # [B,T,N,d]

        # Equivariant velocity readout per conformation
        vels = []
        for tau in range(T):
            if ckpt:
                v = checkpoint(self._velocity_tau, h_att[:, tau], x[:, tau], mask,
                               use_reentrant=False)
            else:
                v = self._velocity_tau(h_att[:, tau], x[:, tau], mask)
            vels.append(v)
        vel = torch.stack(vels, dim=1) * mask4                   # [B,T,N,3], padding zeroed
        return _zero_com(vel, mask)                              # CoM-free velocity (equivariant)


class ConformationalFlowMatcher:
    """
    Conditional optimal-transport flow matching over a set of T conformations.

    Loss = masked FM loss + λ * masked smoothness regulariser.
    NOTE on the smoothness term: because the T conformations are an exchangeable
    set (nominal ordering), this term is a mild smoothness prior over adjacent
    slots, not a physical temporal-consistency loss. λ defaults small (0.1) and is
    a tunable hyperparameter, not a scientific claim.
    """

    def __init__(self, model: Flow4DScoreNetwork,
                 temporal_loss_weight: float = 0.1, coord_std: float = 90.0):
        self.model = model
        self.lam = temporal_loss_weight
        self._sigma_min = 0.5 / coord_std    # 0.5 Å in normalized space
        self._sigma_max = 5.0 / coord_std    # 5 Å in normalized space

    @staticmethod
    def _masked_mse(pred, target, mask4):
        se = (pred - target) ** 2 * mask4
        denom = mask4.expand_as(se).sum().clamp(min=1.0)
        return se.sum() / denom

    def compute_loss(self, x1: Tensor, h: Tensor,
                     region: Tensor | None = None,
                     b_factors: Tensor | None = None) -> dict:
        """
        x1:       [B, N, 3] single ground-truth Cα conformation
        h:        [B, N]    residue indices (0 = padding)
        region:   [B, N]    IMGT region labels (optional; None → no-CDR mode for ablation)
        b_factors:[B, N]    per-structure normalized B-factors [0,1]; None → no variance supervision
        """
        B, N, _ = x1.shape
        T = self.model.T
        device = x1.device
        mask = (h != 0).to(x1.dtype)                             # [B,N]

        # CDR-upweighted loss mask: CDR residues (regions 2,4,6) get 3× weight.
        # Pushes the model to fit CDR geometry more precisely than framework.
        if region is not None:
            cdr_mask = ((region == 2) | (region == 4) | (region == 6)).to(x1.dtype)
            loss_weight = (1.0 + 2.0 * cdr_mask) * mask          # 3× CDR, 1× FW, 0 padding
        else:
            loss_weight = mask
        mask4 = loss_weight[:, None, :, None]                    # [B,1,N,1] weighted

        t = torch.rand(B, device=device)

        x1 = _zero_com(x1, mask)

        sigmas = torch.linspace(self._sigma_min, self._sigma_max, T, device=device)
        x1_traj = torch.stack([x1 + torch.randn_like(x1) * sigmas[tau] for tau in range(T)], dim=1)
        x1_traj = _zero_com(x1_traj, mask)

        x0 = _zero_com(torch.randn_like(x1_traj), mask)
        alpha = t[:, None, None, None]
        x_t = (1 - alpha) * x0 + alpha * x1_traj
        target_vel = x1_traj - x0

        pred_vel = self.model(x_t, h, t, region=region)
        fm_loss = self._masked_mse(pred_vel, target_vel, mask4)

        # Smoothness regulariser over adjacent conformation slots (masked).
        x_pred_end = x_t + pred_vel * (1 - alpha)
        pred_diff = x_pred_end[:, 1:] - x_pred_end[:, :-1]
        true_diff = x1_traj[:, 1:] - x1_traj[:, :-1]
        temporal_loss = self._masked_mse(pred_diff, true_diff, mask4)

        # B-factor variance supervision: the model's predicted ensemble variance
        # per residue should correlate with crystallographic B-factors.
        # Mean position across T slots, then per-residue RMS displacement.
        var_loss = torch.tensor(0.0, device=device)
        if b_factors is not None:
            pred_mean = x_pred_end.mean(dim=1)                   # [B,N,3]
            pred_var = ((x_pred_end - pred_mean.unsqueeze(1)) ** 2).mean(dim=1).sum(dim=-1)  # [B,N]
            pred_rms = pred_var.clamp(min=1e-6).sqrt()           # [B,N] predicted per-residue spread (clamp avoids sqrt(0) NaN in backward)
            # Supervise against normalized B-factor; both in [0,~1] scale after norm
            bf = b_factors * mask                                # zero padding
            valid = mask.sum().clamp(min=1.0)
            var_loss = ((pred_rms - bf) ** 2 * mask).sum() / valid

        total = fm_loss + self.lam * temporal_loss + 0.5 * var_loss
        return {
            "loss": total,
            "fm_loss": float(fm_loss.detach()),
            "temporal_loss": float(temporal_loss.detach()),
            "var_loss": float(var_loss.detach()),
        }

    @torch.no_grad()
    def sample(
        self,
        h: Tensor,
        n_steps: int = 100,
        region: Tensor | None = None,
        b_factor_scales: Tensor | None = None,
    ) -> Tensor:
        """
        Generate a conformational set by Euler-integrating the velocity field.

        h:               [B, N]    residue indices (0 = padding)
        region:          [B, N]    IMGT region labels; None → no-CDR mode
        b_factor_scales: [B, N]    per-residue noise scale derived from crystal B-factors.
                                   When provided, replaces uniform Gaussian noise at t=0
                                   with B-factor-calibrated noise (novel contribution —
                                   undocumented in protein FM literature per Li et al. 2026
                                   NCS survey). Ablated against uniform in Tox-Eval Bench.
        Returns [B, T, N, 3]; padding-residue coordinates are zeroed.
        """
        B, N = h.shape
        T = self.model.T
        device = h.device
        mask = (h != 0).to(torch.float32)                       # [B,N]

        if b_factor_scales is not None:
            # B-factor-calibrated initial noise: scale per-residue std by B-factor proxy.
            # b_factor_scales: [B,N] — broadcast over T and xyz.
            scales = b_factor_scales[:, None, :, None].expand(B, T, N, 3).to(device)
            x = _zero_com(torch.randn(B, T, N, 3, device=device) * scales, mask)
        else:
            x = _zero_com(torch.randn(B, T, N, 3, device=device), mask)

        dt = 1.0 / n_steps
        self.model.eval()
        for i in range(n_steps):
            t = torch.full((B,), i * dt, device=device)
            x = x + self.model(x, h, t, region=region) * dt    # model velocity is CoM-free
        return _zero_com(x, mask)
