"""Reproductions of weak-supervision sequence baselines and two approximations.

``WeakHMM`` is a single HMM over latent states with two switchable
components, each matching one published baseline:

* ``emission="scalar"`` + learned transition = learned-transition HMM
  (Baum-Welch; HMM-LF / skweak style).
* ``linking=True`` = Linked HMM (Safranchik et al., AAAI 2020): tagging-rule
  accuracy plus SAME/DIFF linking rules, transition matrix learned from the
  votes.  The paper's comparison uses ``emission="scalar"`` so that every
  method estimates one accuracy per LF; ``emission="diag"`` remains available
  as a class-conditional diagnostic.
* ``emission="context"`` = a small CHMM-style approximation (Li et al.,
  ACL 2021): reliability depends on a local vote-context bucket instead of a
  contextual encoder.
* ``emission="connet"`` = a ConNet-style approximation (Lan et al., ACL 2020):
  per-frame agreement gates aggregate the rules, and a learned-transition HMM
  decodes the resulting contextual distribution.  This exploratory variant is
  not used in the paper because it could not be fully beaten in the evaluation.

Deviations from the originals are recorded in
``GPT/papers/pseudocode_sota_20261003.md``.  The linking rules are derived
from the tagging-rule votes themselves so the baselines consume exactly the
same information as A/B1/B2.
"""
from __future__ import annotations

import math

import torch

from func.pws_model import transition_logp_from_mask

ABS = -1
SAME = 1
DIFF = 0

_EYE_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _eye(n: int, dtype: torch.dtype) -> torch.Tensor:
    key = (n, str(dtype))
    if key not in _EYE_CACHE:
        _EYE_CACHE[key] = torch.eye(n, dtype=dtype)
    return _EYE_CACHE[key]


def _logit(value: float) -> float:
    value = min(max(value, 1e-6), 1.0 - 1e-6)
    return math.log(value / (1.0 - value))


def derive_link_votes(votes: torch.Tensor) -> torch.Tensor:
    """Linking rules derived from the tagging rules.

    Rule j votes SAME when it repeats its own vote at consecutive positions,
    DIFF when it changes vote, and ABS when either side abstains.  This keeps
    the information set identical to the one A/B1/B2 consume.
    """
    prev, cur = votes[:-1], votes[1:]
    both = (prev >= 0) & (cur >= 0)
    same = both & (prev == cur)
    diff = both & (prev != cur)
    out = torch.full_like(prev, ABS)
    out[same] = SAME
    out[diff] = DIFF
    return out


def context_ids(votes: torch.Tensor, num_states: int,
                bins: int = 3) -> torch.Tensor:
    """Deterministic local-vote context: coverage x vote concentration.

    This is the same information available to every baseline: no labels or
    external features.  It substitutes for the contextual encoder used by
    CHMM, which is unavailable in the weakly supervised setting here.
    """
    votes = torch.as_tensor(votes, dtype=torch.long)
    active = votes >= 0
    coverage = active.to(dtype=torch.float64).mean(dim=1)
    states = torch.arange(num_states, dtype=torch.long)
    onehot = (votes[:, :, None] == states[None, None, :])
    counts = onehot.sum(dim=1).to(dtype=torch.float64)
    n_active = active.sum(dim=1).clamp(min=1).to(dtype=torch.float64)
    concentration = counts.max(dim=1).values / n_active
    bounds = torch.linspace(0.0, 1.0, bins + 1,
                            dtype=torch.float64)[1:-1]
    cov_bin = torch.bucketize(coverage, bounds, right=True)
    con_bin = torch.bucketize(concentration, bounds, right=True)
    return (cov_bin * bins + con_bin).to(dtype=torch.long)


class WeakHMM(torch.nn.Module):
    """Unified HMM label model for the two baselines."""

    def __init__(
        self,
        num_states: int,
        num_labelers: int,
        *,
        emission: str = "scalar",
        linking: bool = False,
        link_mode: str = "both",
        acc_init: float = 0.8,
        abstain_init: float = 0.7,
        stay_init: float = 0.9,
        link_acc_init: float = 0.8,
        transition_mask: torch.Tensor | None = None,
        respect_mask: bool = False,
        transition: str = "learned",
        stay_prob: float = 0.95,
        forbidden_prob: float = 0.0,
        residual_mode: str = "spread",
    ) -> None:
        super().__init__()
        if emission not in ("scalar", "diag", "context", "connet"):
            raise ValueError(
                "emission must be 'scalar', 'diag', 'context', or 'connet'"
            )
        self.num_states = int(num_states)
        self.num_labelers = int(num_labelers)
        self.emission = emission
        self.linking = bool(linking)
        if link_mode not in ("both", "same", "single"):
            raise ValueError("link_mode must be 'both', 'same', or 'single'")
        self.link_mode = link_mode
        self.respect_mask = bool(respect_mask)
        if transition not in ("learned", "fixed"):
            raise ValueError("transition must be 'learned' or 'fixed'")
        self.transition = transition
        L, M = self.num_states, self.num_labelers

        self.n_context_bins = 3
        self.n_context = self.n_context_bins ** 2
        if emission == "scalar" or emission == "connet":
            self.acc_logit = torch.nn.Parameter(
                torch.full((M,), _logit(acc_init), dtype=torch.float64))
        elif emission == "context":
            self.acc_logit = torch.nn.Parameter(
                torch.full((M, L, self.n_context), _logit(acc_init),
                           dtype=torch.float64))
        else:
            self.acc_logit = torch.nn.Parameter(
                torch.full((M, L), _logit(acc_init), dtype=torch.float64))
        self.abstain_logit = torch.nn.Parameter(
            torch.full((M,), _logit(abstain_init), dtype=torch.float64))

        if transition == "learned":
            off = (1.0 - stay_init) / (L - 1)
            logits = torch.full((L, L), math.log(off), dtype=torch.float64)
            logits.fill_diagonal_(math.log(stay_init))
            self.trans_logits = torch.nn.Parameter(logits)
        else:
            if transition_mask is None:
                raise ValueError("a fixed transition needs an expert mask")
            self.register_buffer(
                "fixed_logp",
                transition_logp_from_mask(
                    torch.as_tensor(transition_mask, dtype=torch.bool),
                    stay_prob, forbidden_prob, residual_mode),
            )

        if linking:
            self.link_acc_logit = torch.nn.Parameter(
                torch.full((M,), _logit(link_acc_init), dtype=torch.float64))
        if transition_mask is not None:
            self.register_buffer("transition_mask",
                                 torch.as_tensor(transition_mask, dtype=torch.bool))
        else:
            self.transition_mask = None

    def accuracy(self) -> torch.Tensor:
        return torch.sigmoid(self.acc_logit)

    def abstain(self) -> torch.Tensor:
        return torch.sigmoid(-self.abstain_logit)

    def link_accuracy(self) -> torch.Tensor:
        return torch.sigmoid(self.link_acc_logit)

    def transition_logp(self) -> torch.Tensor:
        if self.transition == "fixed":
            return self.fixed_logp
        logits = self.trans_logits
        if self.transition_mask is not None and self.respect_mask:
            logits = logits.masked_fill(~self.transition_mask, float("-inf"))
        return torch.log_softmax(logits, dim=1)

    def emission_logp(self, votes: torch.Tensor) -> torch.Tensor:
        votes = votes.to(dtype=torch.long)
        T, M = votes.shape
        L = self.num_states
        if self.emission == "connet":
            return self.contextual_aggregate_logp(votes)
        p_emit = self.abstain()
        log_p = torch.log(p_emit)
        log_abs = torch.log1p(-p_emit)
        acc = self.accuracy()
        states = torch.arange(L, dtype=torch.long)
        is_abs = votes == ABS
        is_match = votes[:, :, None] == states[None, None, :]

        if self.emission == "scalar":
            log_acc = torch.log(acc)[None, :, None]
            log_wrong = torch.log1p(-acc)[None, :, None] - math.log(L - 1)
            emitted = torch.where(is_match, log_acc.expand(T, M, L),
                                  log_wrong.expand(T, M, L))
        elif self.emission == "context":
            ctx = context_ids(votes, L, self.n_context_bins)
            acc_t = acc[:, :, ctx].permute(2, 0, 1)  # (T, M, L)
            log_acc = torch.log(acc_t)
            log_wrong = torch.log1p(-acc_t) - math.log(L - 1)
            emitted = torch.where(is_match, log_acc, log_wrong)
        else:
            diag = acc[None, :, :]
            off = torch.log1p(-acc)[None, :, :] - math.log(L - 1)
            emitted = torch.where(is_match, diag, off)
        emitted = emitted + log_p[None, :, None]
        return torch.where(is_abs[:, :, None], log_abs[None, :, None], emitted)

    def sequence_emission(self, votes: torch.Tensor) -> torch.Tensor:
        if self.emission == "connet":
            return self.contextual_aggregate_logp(votes)
        return self.emission_logp(votes).sum(dim=1)

    def contextual_aggregate_logp(self, votes: torch.Tensor) -> torch.Tensor:
        """Agreement-gated ConNet-style contextual vote distribution."""
        votes = votes.to(dtype=torch.long)
        T, M = votes.shape
        L = self.num_states
        active = votes >= 0
        states = torch.arange(L, dtype=torch.long)
        onehot = (votes[:, :, None] == states[None, None, :]).to(
            dtype=torch.float64)
        eq = (votes[:, :, None] == votes[:, None, :])
        eq = eq & active[:, :, None] & active[:, None, :]
        eq_sum = eq.to(dtype=torch.float64).sum(dim=2) - active.to(
            dtype=torch.float64)
        other = active.to(dtype=torch.float64).sum(dim=1, keepdim=True) - active.to(
            dtype=torch.float64)
        agreement = eq_sum / other.clamp(min=1.0)
        gate_logits = 2.0 * agreement
        gate_logits = gate_logits.masked_fill(~active, -1e9)
        gate = torch.softmax(gate_logits, dim=1) * active.to(
            dtype=torch.float64)
        gate = gate / gate.sum(dim=1, keepdim=True).clamp(min=1e-9)
        q = (gate[:, :, None] * onehot).sum(dim=1)
        q = q / q.sum(dim=1, keepdim=True).clamp(min=1e-9)
        q = 0.98 * q + 0.02 / L
        return torch.log(q)

    def link_terms(self, link_votes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (c, d) each (T-1,); link log-odds = c + d * [a == b]."""
        if self.link_mode == "same":
            link_votes = link_votes.clone()
            link_votes[link_votes == DIFF] = ABS
        elif self.link_mode == "single":
            link_votes = link_votes.clone()
            link_votes[:, 1:] = ABS
        alpha = self.link_accuracy().clamp(1e-6, 1.0 - 1e-6)
        link_votes = link_votes.to(dtype=torch.long)
        non_abs = (link_votes != ABS).to(dtype=torch.float64)
        prop = non_abs.mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
        log_alpha = torch.log(alpha)
        log_wrong = torch.log1p(-alpha)
        log_prop = torch.log(prop)
        is_same = (link_votes == SAME).to(dtype=torch.float64)
        is_diff = (link_votes == DIFF).to(dtype=torch.float64)
        same_case = is_same * (log_alpha + log_prop) + is_diff * (log_wrong + log_prop)
        diff_case = is_same * (log_wrong + log_prop) + is_diff * (log_alpha + log_prop)
        c = diff_case.sum(dim=1)
        d = (same_case - diff_case).sum(dim=1)
        return c, d

    def _fb(self, emission: torch.Tensor, c=None, d=None):
        T = emission.shape[0]
        log_a = self.transition_logp()
        L = self.num_states
        if c is None:
            log_a_ts = log_a.unsqueeze(0).expand(T - 1, L, L)
        else:
            eye = _eye(L, emission.dtype)
            log_a_ts = (log_a.unsqueeze(0) + c[:, None, None]
                        + d[:, None, None] * eye.unsqueeze(0))
        alphas: list[torch.Tensor] = []
        betas: list[torch.Tensor | None] = [None] * T
        a0 = emission[0]
        a0 = a0 - a0.max()
        alphas.append(a0)
        for t in range(1, T):
            a = emission[t] + torch.logsumexp(alphas[-1][:, None] + log_a_ts[t - 1], dim=0)
            a = a - a.max()
            alphas.append(a)
        betas[T - 1] = torch.zeros_like(alphas[T - 1])
        for t in range(T - 2, -1, -1):
            b = torch.logsumexp(
                log_a_ts[t] + emission[t + 1][None, :] + betas[t + 1][None, :], dim=1)
            b = b - b.max()
            betas[t] = b
        return alphas, betas, log_a_ts

    @staticmethod
    def gamma_from(alphas, betas) -> torch.Tensor:
        log_g = torch.stack([alphas[t] + betas[t] for t in range(len(alphas))], dim=0)
        log_g = log_g - torch.logsumexp(log_g, dim=1, keepdim=True)
        return log_g.exp()

    def log_marginal(self, emission: torch.Tensor, c=None, d=None) -> torch.Tensor:
        alphas, _, _ = self._fb(emission, c, d)
        out = torch.logsumexp(alphas[-1], dim=0)
        if c is not None:
            out = out + c.sum()
        return out

    def viterbi(self, emission: torch.Tensor, c=None, d=None) -> torch.Tensor:
        T = emission.shape[0]
        log_a = self.transition_logp()
        eye = _eye(self.num_states, emission.dtype)
        dp = emission[0].clone()
        back = torch.zeros(T, self.num_states, dtype=torch.long)
        for t in range(1, T):
            a_t = log_a
            if c is not None:
                a_t = a_t + c[t - 1] + d[t - 1] * eye
            best, idx = (dp[:, None] + a_t).max(dim=0)
            dp = emission[t] + best
            back[t] = idx
        path = torch.zeros(T, dtype=torch.long)
        path[T - 1] = int(dp.argmax())
        for t in range(T - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        return path

    def _m_step(self, votes, gamma, link_votes, xi, alpha_prior=1.5,
                ctx=None):
        votes = votes.to(dtype=torch.long)
        active = (votes != ABS).to(dtype=torch.float64)
        L = self.num_states
        with torch.no_grad():
            p_emit = active.mean(dim=0).clamp(1e-4, 1.0 - 1e-4)
            self.abstain_logit.copy_(-torch.logit(p_emit))
            if self.emission == "connet":
                pass
            elif self.emission == "context":
                for c in range(self.n_context):
                    mask = ctx == c
                    if int(mask.sum()) == 0:
                        continue
                    active_c = active[mask]
                    votes_c = votes[mask]
                    gamma_c = gamma[mask]
                    states = torch.arange(L, dtype=torch.long)
                    onehot = (votes_c[:, :, None] == states[None, None, :]).to(
                        dtype=torch.float64)
                    hit = torch.einsum("tjl,tl->jl", onehot, gamma_c)
                    denom = torch.einsum("tj,tl->jl", active_c, gamma_c)
                    acc = (hit + alpha_prior - 1.0) / (
                        denom + 2.0 * alpha_prior - 2.0).clamp(min=1e-9)
                    acc = acc.clamp(min=0.02, max=1.0 - 1e-4)
                    self.acc_logit[:, :, c].copy_(
                        torch.logit(acc.clamp(1e-6, 1 - 1e-6)))
            elif self.emission == "scalar":
                hit = (gamma.gather(1, votes.clamp(min=0)) * active
                       * (votes >= 0).to(dtype=torch.float64)).sum(dim=0)
                denom = active.sum(dim=0)
                acc = (hit + alpha_prior - 1.0) / (
                    denom + 2.0 * alpha_prior - 2.0).clamp(min=1e-9)
                acc = acc.clamp(min=0.02, max=1.0 - 1e-4)
                self.acc_logit.copy_(torch.logit(acc.clamp(1e-6, 1 - 1e-6)))
            else:
                states = torch.arange(L, dtype=torch.long)
                onehot = (votes[:, :, None] == states[None, None, :]).to(
                    dtype=torch.float64)  # (T, M, L)
                hit = torch.einsum("tjl,tl->jl", onehot, gamma)
                denom = torch.einsum("tj,tl->jl", active, gamma)
                acc = (hit + alpha_prior - 1.0) / (
                    denom + 2.0 * alpha_prior - 2.0).clamp(min=1e-9)
                acc = acc.clamp(min=0.02, max=1.0 - 1e-4)
                self.acc_logit.copy_(torch.logit(acc.clamp(1e-6, 1 - 1e-6)))
            if self.linking and link_votes is not None:
                act = (link_votes != ABS).to(dtype=torch.float64)
                diag_mass = xi.diagonal(dim1=1, dim2=2).sum(dim=-1)  # (T-1,)
                total = xi.sum(dim=(1, 2))
                is_same = (link_votes == SAME).to(dtype=torch.float64)
                is_diff = (link_votes == DIFF).to(dtype=torch.float64)
                correct = diag_mass[:, None] * is_same + (total - diag_mass)[:, None] * is_diff
                correct = (correct * act).sum(dim=0)
                denom = act.sum(dim=0)
                acc = (correct + alpha_prior - 1.0) / (
                    denom + 2.0 * alpha_prior - 2.0).clamp(min=1e-9)
                acc = acc.clamp(min=0.02, max=1.0 - 1e-4)
                self.link_acc_logit.copy_(torch.logit(acc.clamp(1e-6, 1 - 1e-6)))
            if self.transition == "learned":
                trans = xi.sum(dim=0)
                trans = trans + 0.1
                if self.transition_mask is not None and self.respect_mask:
                    trans = trans.masked_fill(~self.transition_mask, 0.0)
                trans = trans / trans.sum(dim=1, keepdim=True).clamp(min=1e-12)
                trans = trans.clamp(min=1e-12)
                self.trans_logits.copy_(torch.log(trans))

    def fit(
        self,
        votes: torch.Tensor,
        *,
        iterations: int = 30,
        verbose: bool = False,
    ) -> list[float]:
        """Fit by marginal-likelihood EM."""
        votes = votes.to(dtype=torch.long)
        link_votes = derive_link_votes(votes) if self.linking else None
        ctx = (context_ids(votes, self.num_states, self.n_context_bins)
               if self.emission == "context" else None)
        c = d = None
        if self.linking:
            c, d = self.link_terms(link_votes)

        def e_step():
            emission = self.sequence_emission(votes)
            with torch.no_grad():
                alphas, betas, log_a_ts = self._fb(emission, c, d)
                gamma = self.gamma_from(alphas, betas)
                alpha_stack = torch.stack(alphas[:-1], dim=0)
                beta_stack = torch.stack(betas[1:], dim=0)
                log_xi = (alpha_stack[:, :, None] + log_a_ts
                          + emission[1:][:, None, :] + beta_stack[:, None, :])
                xi = torch.softmax(
                    log_xi.view(log_xi.shape[0], -1), dim=1).view(
                        log_xi.shape[0], self.num_states, self.num_states)
            return gamma, xi

        loss_trace: list[float] = []
        for it in range(iterations):
            if self.linking:
                c, d = self.link_terms(link_votes)
            gamma, xis = e_step()
            self._m_step(votes, gamma, link_votes, xis, ctx=ctx)
            with torch.no_grad():
                nll = -float(self.log_marginal(self.sequence_emission(votes), c, d))
            loss_trace.append(nll)
            if verbose and (it % 10 == 0 or it == iterations - 1):
                print(f"  iter {it}: nll={nll:.4f}")
        return loss_trace

    @torch.no_grad()
    def predict(self, votes: torch.Tensor) -> torch.Tensor:
        votes = votes.to(dtype=torch.long)
        link_votes = derive_link_votes(votes) if self.linking else None
        c = d = None
        if self.linking:
            c, d = self.link_terms(link_votes)
        return self.viterbi(self.sequence_emission(votes), c, d)


