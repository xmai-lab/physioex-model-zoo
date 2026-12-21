# ruff: noqa
# fmt: off
"""Multimodal ChannelNet: the three single-channel networks (EEG, EOG, EMG) joined by gated cross-modal connections.

The branches are pretrained single-channel networks with the block API of ``ChannelNet``
(physioex/models/seqsleepnet_clean.py) or ``SleepTransformerChannel`` (physioex/models/sleeptransformer_clean.py),
used unchanged and run in lockstep, block by block. All modalities share the same 29 STFT frames per epoch, so frame-level states are aligned.

Connection points (every one on a LayerNorm output, which also feeds the branch's own next block):
    F  epoch-LSTM layers L1..L4  (B*L, 29, 128), per frame
    E  epoch embedding e_t       (B, L, 128), after attention
    Q  sequence-GRU layers G1..G4 (B, L, 128), per epoch

At a point, for target m:  h_m <- h_m + sum_{n != m} g_mn * W_mn(hook(h_n)),  g_mn a scalar initialised to 0, so with
all gates at 0 the model equals the three pretrained networks. The source goes through a ``GradHook``
(identity / detach / grl).

Heads: fused Linear(3*128 -> 5) on [q_EEG, q_EOG, q_EMG], plus the pretrained per-branch classifiers (auxiliary).

Occlusion (training, per sample): an occluded modality sends nothing (all its outgoing connections are zeroed and its
q is zeroed in the fused head, kept q rescaled as in inverted dropout); its branch still runs and its auxiliary head
still sees its own q.

Ported verbatim from physioex branch ``39-zoo`` (commit 5e2f1c2); only the imports changed.
Also holds ``WholeNightNet`` (physioex.models.wholenight).
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import torch
import copy

from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from physioex_zoo.layers import MultiChannelStager, WholeNightStager
from physioex_zoo.blocks import GradHook
from physioex_zoo.channel import ChannelNet

MODALITIES = ("EEG", "EOG", "EMG")


def point_names(points: Iterable[str], n_lstm: int = 4, n_gru: int = 4) -> list:
    """Expand {'F','E','Q'} to the concrete connection sites: F1..F4, E, Q1..Q4."""
    sites = []
    if "F" in points:
        sites += [f"F{i + 1}" for i in range(n_lstm)]
    if "E" in points:
        sites += ["E"]
    if "Q" in points:
        sites += [f"Q{i + 1}" for i in range(n_gru)]
    return sites


class CrossConnection(nn.Module):
    """All ordered pairs (n -> m) between modalities at one site."""

    def __init__(self, modalities: Sequence[str], dim: int = 128, hook: str = "identity", lam: float = 1.0):
        super().__init__()
        self.mods = list(modalities)
        self.pairs = [(n, m) for m in self.mods for n in self.mods if n != m]
        self.W = nn.ModuleDict({f"{n}_{m}": nn.Linear(dim, dim) for n, m in self.pairs})
        self.g = nn.ParameterDict({f"{n}_{m}": nn.Parameter(torch.zeros(())) for n, m in self.pairs})
        for lin in self.W.values():
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.hook = GradHook(hook, lam)

    def forward(self, h: Dict[str, torch.Tensor], send: Optional[Dict[str, torch.Tensor]] = None,
                enabled: bool = True) -> Dict[str, torch.Tensor]:
        """h: {m: (N, ..., dim)}; send: {m: (N,) 0/1} per-sample sender mask (occlusion), broadcast over the rest."""
        if not enabled:
            return h
        out = dict(h)
        for n, m in self.pairs:
            src = self.hook(h[n])
            msg = self.g[f"{n}_{m}"] * self.W[f"{n}_{m}"](src)
            if send is not None:
                msg = msg * send[n].view(-1, *([1] * (msg.dim() - 1)))
            out[m] = out[m] + msg
        return out

    def gates(self) -> Dict[str, float]:
        return {k: float(v.detach()) for k, v in self.g.items()}


class MultiChannelNet(MultiChannelStager, nn.Module):
    """forward(x: {m: (B, L, 3000)}, offset_db: {m: (B,)} or None, occlude: {m: (B,) 1 = occluded} or None)
    -> (fused logits (B, L, 5), aux logits {m: (B, L, 5)}, out dict)."""

    def __init__(self, branches: Dict[str, ChannelNet], points: Iterable[str] = (), hook: str = "identity",
                 n_classes: int = 5):
        super().__init__()
        self.mods = [m for m in MODALITIES if m in branches]
        self.branches = nn.ModuleDict({m: branches[m] for m in self.mods})
        b0 = self.branches[self.mods[0]]
        self.n_lstm, self.n_gru = b0.n_epoch_blocks, b0.n_seq_blocks
        dim = b0.dim
        self.sites = point_names(set(points), self.n_lstm, self.n_gru)
        self.conn = nn.ModuleDict({s: CrossConnection(self.mods, dim, hook) for s in self.sites})
        self.fused = nn.Linear(len(self.mods) * dim, n_classes)
        self.disabled: set = set()          # sites switched off (ablation / forgetting check)
        self.frozen_branches = False         # True (stages S1/S2): branches stay in eval() mode while training

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.frozen_branches:
            self.branches.eval()             # frozen features without dropout noise
            # cuDNN RNNs cannot run backward in eval mode, and the F/Q connections need gradients through the frozen
            # recurrent layers: keep them in train mode (1-layer RNNs: no internal dropout, same output as eval)
            for mod in self.branches.modules():
                if isinstance(mod, nn.RNNBase):
                    mod.train(True)
        return self

    # --- helpers -------------------------------------------------------------------------------------------------
    def _connect(self, site: str, h: Dict[str, torch.Tensor], send) -> Dict[str, torch.Tensor]:
        if site not in self.conn:
            return h
        return self.conn[site](h, send, enabled=site not in self.disabled)

    def gates(self) -> Dict[str, Dict[str, float]]:
        return {s: c.gates() for s, c in self.conn.items()}

    def new_parameters(self):
        return list(self.conn.parameters()) + list(self.fused.parameters())

    def branch_parameters(self):
        return list(self.branches.parameters())

    # --- forward -------------------------------------------------------------------------------------------------
    def forward(self, x: Dict[str, torch.Tensor], offset_db: Optional[Dict[str, torch.Tensor]] = None,
                occlude: Optional[Dict[str, torch.Tensor]] = None):
        m0 = self.mods[0]
        B, L, _ = x[m0].shape
        out: Dict[str, torch.Tensor] = {}
        send_e = None if occlude is None else {m: 1.0 - occlude[m].float() for m in self.mods}       # (B,)
        send_f = None if send_e is None else {m: v.repeat_interleave(L) for m, v in send_e.items()}  # (B*L,)

        # input chain per branch (no connection here: its output is not normalised)
        h = {}
        for m in self.mods:
            off = None if offset_db is None or m not in offset_db else offset_db[m]
            h[m], out[f"{m}.F"] = self.branches[m].stem(x[m], off)

        # epoch encoder, block by block, with frame-level connections
        for i in range(self.n_lstm):
            for m in self.mods:
                h[m], raw = self.branches[m].epoch_block(i, h[m])
                if raw is not None:
                    out[f"{m}.L{i + 1}_raw"] = raw
            h = self._connect(f"F{i + 1}", h, send_f)
            for m in self.mods:
                out[f"{m}.L{i + 1}"] = h[m]
                h[m] = self.branches[m].drop_epoch(h[m])          # branch dropout (identity unless p > 0)

        # pooling, epoch embedding, epoch-level connection
        e = {}
        for m in self.mods:
            e[m], out[f"{m}.alpha"] = self.branches[m].pool(h[m], B, L)
        e = self._connect("E", e, send_e)
        for m in self.mods:
            out[f"{m}.e"] = e[m]
            e[m] = self.branches[m].drop_e(e[m])

        # sequence encoder, block by block, with epoch-level connections
        q = {m: self.branches[m].seq_start(e[m]) for m in self.mods}
        for i in range(self.n_gru):
            for m in self.mods:
                q[m], raw = self.branches[m].seq_block(i, q[m])
                if raw is not None:
                    out[f"{m}.G{i + 1}_raw"] = raw
            q = self._connect(f"Q{i + 1}", q, send_e)
            for m in self.mods:
                out[f"{m}.G{i + 1}"] = q[m]
                q[m] = self.branches[m].drop_seq(q[m])

        aux = {m: self.branches[m].head(q[m]) for m in self.mods}
        qs = [q[m] for m in self.mods]
        if send_e is not None:
            keep = torch.stack([send_e[m] for m in self.mods], -1)                      # (B, M)
            scale = len(self.mods) / keep.sum(-1, keepdim=True).clamp(min=1)            # inverted dropout
            qs = [qm * (keep[:, k:k + 1] * scale).view(B, 1, 1) for k, qm in enumerate(qs)]
        logits = self.fused(torch.cat(qs, -1))
        out["logits"] = logits
        return logits, aux, out


def occlusion_probs(kappa: Dict[str, float], scale: float = 0.5) -> Dict[str, float]:
    """Accuracy-weighted occlusion: the better a channel, the more often it is hidden. p_m = scale * k_m / max k."""
    mx = max(kappa.values())
    return {m: scale * k / mx for m, k in kappa.items()}


def sample_occlusion(B: int, probs: Dict[str, float], mods: Sequence[str], device) -> Dict[str, torch.Tensor]:
    """Independent Bernoulli per modality and sample; samples with every modality occluded are redrawn."""
    p = torch.tensor([probs[m] for m in mods], device=device)
    occ = torch.rand(B, len(mods), device=device) < p
    while True:
        allo = occ.all(-1)
        if not allo.any():
            break
        occ[allo] = torch.rand(int(allo.sum()), len(mods), device=device) < p
    return {m: occ[:, k] for k, m in enumerate(mods)}


# ====================================================================== from physioex.models.wholenight (5e2f1c2)
# Whole-night sequence level on top of a trained multimodal ChannelNet (xmai-lab/sleep-mechinterp#32).
# 
# ``WholeNightNet`` wraps a trained ``MultiChannelNet`` (epoch-level connections only, e.g. S3-F). The epoch level
# (stem, epoch LSTM blocks, F connections, pooling) is frozen and runs without gradient; only the sequence level is
# trained, on sequences of any length (padded batches, ``lengths`` given -> packed GRUs, so the backward direction
# starts at the true end of each sequence).
# 
# Options (each reduces to the wrapped model at initialisation):
#     loops K, tied      the per-branch sequence stack (4 BiGRU + LN) applied K times: q_1 = f(e), q_k = q_{k-1} +
#                        a_k * f_k(q_{k-1}), a_k a learnable scalar initialised to 0; f_k = f (tied) or a copy of it
#     night_head         new masked BiGRU stack (2 layers, 384 -> 384) on the fused input [q_EEG, q_EOG, q_EMG]:
#                        z <- z + c * LN(BiGRU(z)), c initialised to 0, then the fused head
#     freeze_seq         per-branch sequence stacks and auxiliary heads frozen (only new modules + fused head train)
# 
# forward(x {m: (B, L, E)}, offset_db {m: (B,)}, occlude {m: (B,)}, lengths (B,) or None)
#     -> (fused logits of the last loop, aux logits of the last loop, out) with out["loops"] = [(fused, aux), ...] for
#     deep supervision. With lengths None and B = 1 the computation is the one of ``MultiChannelNet.forward``.
# 


def run_rnn(rnn: nn.RNNBase, x: torch.Tensor, lengths: Optional[torch.Tensor]) -> torch.Tensor:
    """Batch-first RNN; packed when lengths is given (outputs at padded positions are 0)."""
    if lengths is None:
        return rnn(x)[0]
    p = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
    return pad_packed_sequence(rnn(p)[0], batch_first=True, total_length=x.shape[1])[0]


class SeqStack(nn.Module):
    """A copy of a branch's sequence stack (SplitRNN rnns + norms), run with lengths."""

    def __init__(self, split_rnn: nn.Module):
        super().__init__()
        self.rnns = copy.deepcopy(split_rnn.rnns)
        self.norms = copy.deepcopy(split_rnn.norms)

    def forward(self, q, lengths=None):
        for rnn, ln in zip(self.rnns, self.norms):
            q = ln(run_rnn(rnn, q, lengths))
        return q


class NightHead(nn.Module):
    def __init__(self, dim: int, layers: int = 2):
        super().__init__()
        self.rnns = nn.ModuleList(nn.GRU(dim, dim // 2, batch_first=True, bidirectional=True) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        self.c = nn.Parameter(torch.zeros(()))

    def forward(self, z, lengths=None):
        h = z
        for rnn, ln in zip(self.rnns, self.norms):
            h = ln(run_rnn(rnn, h, lengths))
        return z + self.c * h


class WholeNightNet(WholeNightStager, nn.Module):
    def __init__(self, mm: MultiChannelNet, loops: int = 1, tied: bool = True, night_head: bool = False,
                 freeze_seq: bool = False):
        super().__init__()
        assert not any(s.startswith("Q") or s == "E" for s in mm.sites), "only epoch-level (F) connections"
        self.mm = mm
        self.mods = mm.mods
        self.loops, self.tied = loops, tied
        self.gain = nn.ParameterDict({f"{m}_{k}": nn.Parameter(torch.zeros(())) for m in self.mods
                                      for k in range(1, loops)})
        self.extra = nn.ModuleDict()                       # untied copies f_k, k >= 1
        if loops > 1 and not tied:
            for m in self.mods:
                for k in range(1, loops):
                    self.extra[f"{m}_{k}"] = SeqStack(mm.branches[m].seq_rnn)
        self.night = NightHead(len(self.mods) * mm.branches[self.mods[0]].dim) if night_head else None
        self.freeze_seq = freeze_seq
        # frozen part: everything of the wrapped model except the sequence stacks and the heads
        for p in mm.parameters():
            p.requires_grad_(False)
        for m in self.mods:
            if not freeze_seq:
                for p in list(mm.branches[m].seq_rnn.parameters()) + list(mm.branches[m].clf.parameters()):
                    p.requires_grad_(True)
        for p in mm.fused.parameters():
            p.requires_grad_(True)

    @property
    def disabled(self):
        return self.mm.disabled

    @disabled.setter
    def disabled(self, v):                                  # voting() switches connection sites off on the model
        self.mm.disabled = set(v)

    # --- parameter groups ----------------------------------------------------------------------------------------
    def seq_parameters(self):
        ps = [] if self.freeze_seq else [p for m in self.mods for p in self.mm.branches[m].seq_rnn.parameters()]
        return ps + list(self.extra.parameters())

    def head_parameters(self):
        ps = [] if self.freeze_seq else [p for m in self.mods for p in self.mm.branches[m].clf.parameters()]
        ps += list(self.mm.fused.parameters())
        return ps + ([] if self.night is None else [p for n, p in self.night.named_parameters() if n != "c"])

    def gain_parameters(self):
        """Residual gains of the loops and of the night head (all initialised to 0)."""
        return list(self.gain.parameters()) + ([] if self.night is None else [self.night.c])

    def train(self, mode: bool = True):
        super().train(mode)
        self.mm.eval()                                      # frozen epoch level, no dropout anywhere in the branches
        if mode and not self.freeze_seq:                    # trainable sequence stacks (cuDNN RNN backward needs it)
            for m in self.mods:
                self.mm.branches[m].seq_rnn.train()
        return self

    # --- forward -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def epoch_level(self, x, offset_db=None, occlude=None):
        """Frozen part of MultiChannelNet.forward up to the epoch embeddings e {m: (B, L, 128)}."""
        mm = self.mm
        B, L, _ = x[self.mods[0]].shape
        send_e = None if occlude is None else {m: 1.0 - occlude[m].float() for m in self.mods}
        send_f = None if send_e is None else {m: v.repeat_interleave(L) for m, v in send_e.items()}
        h = {}
        for m in self.mods:
            off = None if offset_db is None or m not in offset_db else offset_db[m]
            h[m], _ = mm.branches[m].stem(x[m], off)
        for i in range(mm.n_lstm):
            for m in self.mods:
                h[m], _ = mm.branches[m].epoch_block(i, h[m])
            h = mm._connect(f"F{i + 1}", h, send_f)
            for m in self.mods:
                h[m] = mm.branches[m].drop_epoch(h[m])
        e = {}
        for m in self.mods:
            e[m], _ = mm.branches[m].pool(h[m], B, L)
            e[m] = mm.branches[m].drop_e(e[m])
        return e, send_e

    def _f(self, m, k, q, lengths):
        if k > 0 and not self.tied:
            return self.extra[f"{m}_{k}"](q, lengths)
        br = self.mm.branches[m]
        if lengths is None:                                 # exactly the MultiChannelNet path
            for i in range(self.mm.n_gru):
                q, _ = br.seq_block(i, q)
                q = br.drop_seq(q)
            return q
        for rnn, ln in zip(br.seq_rnn.rnns, br.seq_rnn.norms):
            q = ln(run_rnn(rnn, q, lengths))
        return q

    def _heads(self, q, send_e, lengths, B):
        mm = self.mm
        aux = {m: mm.branches[m].head(q[m]) for m in self.mods}
        qs = [q[m] for m in self.mods]
        if send_e is not None:
            keep = torch.stack([send_e[m] for m in self.mods], -1)
            scale = len(self.mods) / keep.sum(-1, keepdim=True).clamp(min=1)
            qs = [qm * (keep[:, k:k + 1] * scale).view(B, 1, 1) for k, qm in enumerate(qs)]
        z = torch.cat(qs, -1)
        if self.night is not None:
            z = self.night(z, lengths)
        return mm.fused(z), aux

    def forward(self, x: Dict[str, torch.Tensor], offset_db=None, occlude=None, lengths: Optional[torch.Tensor] = None):
        B = x[self.mods[0]].shape[0]
        e, send_e = self.epoch_level(x, offset_db, occlude)
        q = {m: self.mm.branches[m].seq_start(e[m]) for m in self.mods}
        loops = []
        for k in range(self.loops):
            if k == 0:
                q = {m: self._f(m, 0, q[m], lengths) for m in self.mods}
            else:
                q = {m: q[m] + self.gain[f"{m}_{k}"] * self._f(m, k, q[m], lengths) for m in self.mods}
            loops.append(self._heads(q, send_e, lengths, B))
        logits, aux = loops[-1]
        return logits, aux, {"loops": loops, "logits": logits}
