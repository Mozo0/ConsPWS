from __future__ import annotations

import math
import itertools

import torch
import torch.nn.functional as F


def _logit(value: float) -> float:
    value = min(max(value, 1e-6), 1.0 - 1e-6)
    return math.log(value / (1.0 - value))


def _softplus_inv(value: float) -> float:
    value = max(value, 1e-6)
    return value + math.log1p(-math.exp(-value))


def transition_logp_from_mask(
    mask: torch.Tensor,
    stay_prob: float | None,
    forbidden_prob: float = 0.0,
    residual_mode: str = "spread",
    stay_per_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a row-normalized transition matrix from an allowed-edge mask.

    ``forbidden_prob`` is the probability assigned to each forbidden edge.
    When a row has allowed non-self edges, ``stay_prob`` is assigned to the
    self-loop and the remaining mass is split across those allowed edges. If a
    row contains only its self-loop, the unused mass remains on that loop.

    ``residual_mode`` controls how that remaining mass is allocated.

    ``spread`` (default, original protocol): the residual ``1 - stay_prob`` is
    split uniformly over the *allowed* non-self edges, so a sparse graph raises
    each edge probability and effectively weakens persistence.

    ``renormalize``: the residual is first split over *all* non-self states as
    in an unconstrained dwell prior, and the row is then renormalized onto the
    allowed support, which reabsorbs the forbidden mass into the self-loop.
    The odds of an allowed transition relative to staying are then identical to
    the dwell-only model, so the comparison isolates the support constraint.

    ``stay_per_state`` overrides ``stay_prob`` row by row. It exists to build
    the matched dwell-only control: give the fully connected graph the same
    per-row self-loop mass that the constrained model produces, so the two
    models differ in the support alone.
    """
    mask = torch.as_tensor(mask, dtype=torch.bool)
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError("transition mask must be square")
    num_states = mask.shape[0]
    if forbidden_prob < 0.0:
        raise ValueError("forbidden_prob must be non-negative")
    if residual_mode not in ("spread", "renormalize"):
        raise ValueError(f"unknown residual_mode {residual_mode}")
    if stay_per_state is not None:
        stay_per_state = torch.as_tensor(stay_per_state, dtype=torch.float64)
        if stay_per_state.numel() != num_states:
            raise ValueError("stay_per_state must hold one value per state")

    log_a = torch.full(
        (num_states, num_states), float("-inf"), dtype=torch.float64
    )
    for src in range(num_states):
        allowed = mask[src].nonzero(as_tuple=False).flatten().tolist()
        if not allowed:
            raise ValueError("each transition row must contain an allowed edge")
        if stay_prob is None and stay_per_state is None:
            mass = 1.0 / len(allowed)
            for dst in allowed:
                log_a[src, dst] = math.log(mass)
            continue
        row_stay = (float(stay_per_state[src]) if stay_per_state is not None
                    else float(stay_prob))
        if not 0.0 < row_stay < 1.0:
            raise ValueError("stay probabilities must lie strictly between zero and one")
        if src not in allowed:
            raise ValueError("a dwell prior requires a self-loop in every row")

        forbidden = [dst for dst in range(num_states) if dst not in allowed]
        forbidden_mass = len(forbidden) * forbidden_prob
        if forbidden_mass >= 1.0:
            raise ValueError("forbidden edge probabilities exhaust the row mass")
        for dst in forbidden:
            if forbidden_prob > 0.0:
                log_a[src, dst] = math.log(forbidden_prob)

        edge_targets = [dst for dst in allowed if dst != src]
        if edge_targets:
            if row_stay + forbidden_mass >= 1.0:
                raise ValueError(
                    "stay and forbidden probabilities leave no mass for allowed edges"
                )
            if residual_mode == "renormalize":
                edge_mass = (1.0 - row_stay) / (num_states - 1)
                row = [row_stay] + [edge_mass] * len(edge_targets)
                if forbidden:
                    row += [forbidden_prob] * len(forbidden)
                log_a[src, src] = math.log(row_stay / sum(row))
                for dst in edge_targets:
                    log_a[src, dst] = math.log(edge_mass / sum(row))
                for dst in forbidden:
                    if forbidden_prob > 0.0:
                        log_a[src, dst] = math.log(forbidden_prob / sum(row))
            else:
                log_a[src, src] = math.log(row_stay)
                edge_mass = (1.0 - row_stay - forbidden_mass) / len(edge_targets)
                for dst in edge_targets:
                    log_a[src, dst] = math.log(edge_mass)
        else:
            log_a[src, src] = math.log(1.0 - forbidden_mass)

    return log_a


def matched_stay_from_mask(mask: torch.Tensor, stay_prob: float,
                           max_persistence: float | None = None) -> torch.Tensor:
    """Per-row self-loop mass that ``renormalize`` gives this support.

    A row with ``k`` allowed non-self successors keeps ``stay / (stay +
    k(1-stay)/(L-1))`` on its self-loop. Feeding these values back through
    ``stay_per_state`` on the fully connected graph produces a dwell-only
    control that differs from the constrained model in the hard zeros alone.
    """
    mask = torch.as_tensor(mask, dtype=torch.bool)
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError("transition mask must be square")
    num_states = mask.shape[0]
    edge_mass = (1.0 - stay_prob) / (num_states - 1)
    counts = mask.sum(dim=1).to(torch.float64) - 1.0
    values = stay_prob / (stay_prob + counts * edge_mass)
    if bool((counts <= 0).any()):
        if max_persistence is None:
            raise ValueError(
                "matched dwell control is undefined: at least one state has no "
                "allowed non-self successor, so its self-loop mass would be one; "
                "pass max_persistence to pin those rows instead"
            )
        values = torch.clamp(values, max=max_persistence)
    return values


class PWSSequenceModel(torch.nn.Module):
    """Weakly-supervised temporal label model with constrained transitions.

    Generative model:
      P(V, z) = prod_t prod_j P(v_t^j | z_t) * prod_t P(z_t | z_{t-1})
    where each weak labeler j has an abstain propensity p_abs^j and an
    emit accuracy acc^j (prob. that a non-abstaining vote equals the state).

    Transitions are fixed from an expert graph (hard mask by default); the
    forward pass is a log-domain constrained soft Viterbi with temperature
    tau (tau=1 is exact marginal likelihood; tau>1 is annealed DA-EM).
    """

    def __init__(
        self,
        num_states: int,
        num_labelers: int,
        transition_mask: torch.Tensor,
        abstain_logit_init: float = -0.5,
        accuracy_init: float = 0.8,
        accuracy_min: float | None = None,
        stay_prob: float = 0.95,
        forbidden_prob: float = 0.0,
        residual_mode: str = "spread",
        stay_per_state: torch.Tensor | None = None,
        learn_forbidden: bool = False,
        forbidden_init: float = 8.0,
        learn_transitions: bool = False,
        transition_stay_init: float = 0.9,
        transition_init_from_prior: bool = False,
        respect_mask_in_transitions: bool = False,
        transition_em: bool = False,
        pairwise_dep: bool = False,
        dep_init: float = 0.3,
        state_mask: torch.Tensor | None = None,
        emission: str = "symmetric",
    ):
        super().__init__()
        if num_states < 2:
            raise ValueError("num_states must be >= 2 for the categorical emission model")
        self.num_states = int(num_states)
        self.num_labelers = int(num_labelers)
        mask = torch.as_tensor(transition_mask, dtype=torch.bool)
        self.register_buffer("transition_mask", mask)
        self.register_buffer(
            "transition_logp",
            self._build_transition_logp(mask, stay_prob, forbidden_prob,
                                        residual_mode, stay_per_state),
        )
        self.learn_forbidden = learn_forbidden
        self.learn_transitions = learn_transitions
        self.respect_mask_in_transitions = respect_mask_in_transitions
        self.transition_em = transition_em
        if learn_forbidden:
            self.forbidden_param = torch.nn.Parameter(
                torch.tensor(float(forbidden_init), dtype=torch.float64)
            )
        if learn_transitions:
            if transition_init_from_prior:
                base = self.transition_logp.clone()
                logits = torch.where(
                    torch.isfinite(base),
                    base,
                    torch.full_like(base, -8.0),
                )
            else:
                stay = transition_stay_init
                off = (1.0 - stay) / (self.num_states - 1)
                logits = torch.full(
                    (self.num_states, self.num_states),
                    math.log(off),
                    dtype=torch.float64,
                )
                logits.fill_diagonal_(math.log(stay))
            self.transition_logits = torch.nn.Parameter(logits)
        self.pairwise_dep = pairwise_dep
        self.emission = emission
        if emission == "confusion":
            logit_diag = math.log(0.8)
            logit_off = math.log(0.2 / (self.num_states - 1))
            C = torch.full((self.num_labelers, self.num_states, self.num_states),
                           logit_off, dtype=torch.float64)
            C[:, torch.arange(self.num_states), torch.arange(self.num_states)] = logit_diag
            self.emit_logits = torch.nn.Parameter(C)
        if state_mask is not None:
            self.register_buffer("state_mask", torch.as_tensor(state_mask, dtype=torch.bool))
        else:
            self.state_mask = None
        if pairwise_dep:
            num_pairs = self.num_labelers * (self.num_labelers - 1) // 2
            self.dep_logit = torch.nn.Parameter(
                torch.full((num_pairs,), math.log(max(dep_init, 1e-3)), dtype=torch.float64)
            )
        self.abstain_logit = torch.nn.Parameter(
            torch.full((self.num_labelers,), float(abstain_logit_init), dtype=torch.float64)
        )
        self.accuracy_min = None if accuracy_min is None else float(accuracy_min)
        if self.accuracy_min is None:
            self.acc_logit = torch.nn.Parameter(
                torch.full((self.num_labelers,), _logit(accuracy_init), dtype=torch.float64)
            )
        else:
            self.acc_delta = torch.nn.Parameter(
                torch.full(
                    (self.num_labelers,),
                    _softplus_inv(max(accuracy_init - self.accuracy_min, 1e-3)),
                    dtype=torch.float64,
                )
            )

    def transition_logp_matrix(self) -> torch.Tensor:
        """Effective log transition matrix, including a learned soft term."""
        if self.learn_transitions:
            logits = self.transition_logits
            if self.respect_mask_in_transitions:
                logits = logits.masked_fill(~self.transition_mask, float("-inf"))
            return torch.log_softmax(logits, dim=1)
        if not self.learn_forbidden:
            return self.transition_logp
        forbidden = -F.softplus(self.forbidden_param)
        return torch.where(
            self.transition_mask,
            self.transition_logp,
            forbidden.expand_as(self.transition_logp),
        )

    def _build_transition_logp(
        self,
        mask: torch.Tensor,
        stay_prob: float | None,
        forbidden_prob: float,
        residual_mode: str = "spread",
        stay_per_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return transition_logp_from_mask(mask, stay_prob, forbidden_prob,
                                         residual_mode, stay_per_state)


    def labeler_probs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (p_emit, acc) each of shape (M,)."""
        p_emit = torch.sigmoid(-self.abstain_logit)
        if self.accuracy_min is None:
            acc = torch.sigmoid(self.acc_logit)
        else:
            acc = torch.clamp(
                self.accuracy_min + F.softplus(self.acc_delta),
                max=1.0 - 1e-6,
            )
        return p_emit, acc


    def emission_logp(self, votes: torch.Tensor) -> torch.Tensor:
        """Log emission probabilities P(v_t^j | z_t).

        votes: (T, M) long tensor, -1 = abstain, otherwise state index.
        Returns (T, M, L) float64 log-probabilities.
        """
        votes = votes.to(dtype=torch.long)
        L = self.num_states
        p_emit, acc = self.labeler_probs()  # (M,)
        log_emit = torch.log(p_emit)
        log_abs = torch.log1p(-p_emit)
        if self.emission == "confusion":
            T, M = votes.shape
            logp = torch.zeros(T, M, L, dtype=torch.float64)
            for j in range(M):
                log_soft = torch.log_softmax(self.emit_logits[j], dim=0)  # (L_votes, L_states)
                v = votes[:, j]  # (T,)
                valid = v >= 0
                idx = v.clamp(min=0)
                logp[valid, j, :] = log_soft[idx[valid], :]
            return torch.where(votes[:, :, None] == -1, log_abs[None, :, None],
                               logp + log_emit[None, :, None])
        log_acc = torch.log(acc)
        log_wrong = torch.log1p(-acc) - math.log(L - 1)

        states = torch.arange(L, dtype=torch.long, device=votes.device)  # (L,)
        is_abs = votes == -1  # (T, M)
        is_match = votes[:, :, None] == states[None, None, :]  # (T, M, L)
        emitted = torch.where(
            is_match,
            log_acc[None, :, None],
            log_wrong[None, :, None],
        ) + log_emit[None, :, None]
        return torch.where(
            is_abs[:, :, None],
            log_abs[None, :, None],
            emitted,
        )


    def pairwise_term(self, votes: torch.Tensor) -> torch.Tensor:
        """(T, L) z-dependent LF agreement term: both LFs vote the same wrong state.

        For each pair (j,k) with a shared vote s and strength delta_jk, add
        delta_jk to log P(z) whenever z != s (the pair is jointly wrong). This
        attributes correlated agreement to a dependency rather than inflating
        both accuracies, counteracting collusion between overlapping rules.
        """
        T = votes.shape[0]
        L = self.num_states
        term = torch.zeros(T, L, dtype=torch.float64)
        if not self.pairwise_dep:
            return term
        M = self.num_labelers
        delta = torch.zeros(M, M, dtype=torch.float64)
        pair_idx = 0
        for j in range(M):
            for k in range(j + 1, M):
                delta[j, k] = F.softplus(self.dep_logit[pair_idx])
                delta[k, j] = delta[j, k]
                pair_idx += 1
        both = (votes >= 0).to(dtype=torch.float64)  # (T, M)
        agree = (votes[:, :, None] == votes[:, None, :]) & (votes[:, :, None] >= 0)
        agree = agree.to(dtype=torch.float64)  # (T, M, M)
        base = 0.5 * torch.einsum("jk,tjk->t", delta, agree)  # (T,)
        for z in range(L):
            vote_z = (votes == z).to(dtype=torch.float64)  # (T, M)
            matched = torch.einsum("jk,tjk->t", delta, agree * vote_z[:, None, :])
            term[:, z] = base - 0.5 * matched
        return term

    def sequence_emission(self, votes: torch.Tensor) -> torch.Tensor:
        """(T, L) total log emission = sum over labelers + pairwise terms."""
        logp = self.emission_logp(votes).sum(dim=1) + self.pairwise_term(votes)
        if self.state_mask is not None:
            logp = logp + torch.where(self.state_mask, 0.0, float("-inf"))
        return logp


    def forward_logp(
        self,
        emission_logp: torch.Tensor,
        tau: float = 1.0,
        anneal_axis: str = "both",
    ) -> torch.Tensor:
        """Log marginal likelihood (or tau-annealed free energy) of the sequence."""
        T = emission_logp.shape[0]
        scale_e = 1.0 / tau if anneal_axis in ("both", "emission") else 1.0
        scale_t = 1.0 / tau if anneal_axis in ("both", "transition") else 1.0
        log_a = self.transition_logp_matrix() * scale_t
        alpha = emission_logp[0] * scale_e
        offset = alpha.max()
        alpha = alpha - offset
        for t in range(1, T):
            alpha = emission_logp[t] * scale_e + torch.logsumexp(
                alpha[:, None] + log_a, dim=0
            )
            step_offset = alpha.max()
            alpha = alpha - step_offset
            offset = offset + step_offset
        return (offset + torch.logsumexp(alpha, dim=0)) * tau

    def viterbi(self, emission_logp: torch.Tensor) -> torch.Tensor:
        """Hard Viterbi decoding under the transition mask."""
        T = emission_logp.shape[0]
        log_a = self.transition_logp_matrix()
        dp = emission_logp[0].clone()
        back = torch.zeros(T, self.num_states, dtype=torch.long)
        for t in range(1, T):
            candidates = dp[:, None] + log_a  # (L_prev, L_cur)
            best_values, best_indices = candidates.max(dim=0)
            dp = emission_logp[t] + best_values
            back[t] = best_indices
        path = torch.zeros(T, dtype=torch.long)
        path[T - 1] = int(dp.argmax())
        for t in range(T - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        return path

    def decode_iid(self, per_frame_scores: torch.Tensor) -> torch.Tensor:
        """Per-frame MAP (i.i.d. label model, no temporal constraints).

        per_frame_scores: (T, L) summed log-emission scores per state.
        """
        return per_frame_scores.argmax(dim=1)


    def posterior_marginals(
        self,
        emission_logp: torch.Tensor,
        tau: float = 1.0,
        anneal_axis: str = "both",
    ) -> torch.Tensor:
        """Forward-backward posterior marginal P(z_t | V) at temperature tau."""
        alphas, betas, _log_a, _scale_e = self._forward_backward(
            emission_logp, tau, anneal_axis)
        return self._gamma_from(alphas, betas)

    def _forward_backward(
        self,
        emission_logp: torch.Tensor,
        tau: float = 1.0,
        anneal_axis: str = "both",
    ) -> tuple[list, list, torch.Tensor, float]:
        """Scaled forward-backward filters; per-step shifts cancel in any
        distribution that is normalized over states or over state pairs."""
        T = emission_logp.shape[0]
        scale_e = 1.0 / tau if anneal_axis in ("both", "emission") else 1.0
        scale_t = 1.0 / tau if anneal_axis in ("both", "transition") else 1.0
        log_a = self.transition_logp_matrix() * scale_t

        alphas = [emission_logp[0] * scale_e]
        alphas[0] = alphas[0] - alphas[0].max()
        for t in range(1, T):
            alpha_t = emission_logp[t] * scale_e + torch.logsumexp(
                alphas[-1][:, None] + log_a, dim=0
            )
            alpha_t = alpha_t - alpha_t.max()
            alphas.append(alpha_t)

        betas = [None] * T
        betas[T - 1] = torch.zeros_like(alphas[T - 1])
        for t in range(T - 2, -1, -1):
            beta_t = torch.logsumexp(
                log_a
                + (emission_logp[t + 1] * scale_e)[None, :]
                + betas[t + 1][None, :],
                dim=1,
            )
            beta_t = beta_t - beta_t.max()
            betas[t] = beta_t
        return alphas, betas, log_a, scale_e

    @staticmethod
    def _gamma_from(alphas: list, betas: list) -> torch.Tensor:
        T = len(alphas)
        log_gamma = torch.stack([alphas[t] + betas[t] for t in range(T)], dim=0)
        log_gamma = log_gamma - torch.logsumexp(log_gamma, dim=1, keepdim=True)
        return log_gamma.exp()

    def expected_transitions(
        self,
        emission_logp: torch.Tensor,
        alphas: list,
        betas: list,
        log_a: torch.Tensor,
        scale_e: float,
    ) -> torch.Tensor:
        """Expected transition counts sum_t P(z_{t-1}=i, z_t=j | V)."""
        T = emission_logp.shape[0]
        counts = torch.zeros(self.num_states, self.num_states, dtype=torch.float64)
        for t in range(T - 1):
            log_xi = (alphas[t][:, None]
                      + log_a
                      + (emission_logp[t + 1] * scale_e)[None, :]
                      + betas[t + 1][None, :])
            xi = torch.softmax(log_xi.flatten(), dim=0)
            counts = counts + xi.view(self.num_states, self.num_states)
        return counts

    def _set_accuracy(self, labeler_index: int, accuracy: float) -> None:
        with torch.no_grad():
            if self.accuracy_min is None:
                self.acc_logit[labeler_index] = _logit(accuracy)
            else:
                self.acc_delta[labeler_index] = _softplus_inv(
                    max(accuracy - self.accuracy_min, 1e-3)
                )

    def _m_step(
        self,
        votes: torch.Tensor,
        gamma: torch.Tensor,
        active: torch.Tensor,
        accuracy_lower_bound: float,
        alpha_prior: float = 1.0,
        beta_prior: float = 1.0,
    ) -> None:
        """Closed-form accuracy update from posterior state marginals."""
        if self.emission == "confusion":
            L = self.num_states
            with torch.no_grad():
                for j in range(self.num_labelers):
                    act = active[:, j]
                    if int(act.sum()) == 0:
                        continue
                    voted = votes[:, j]
                    counts = torch.zeros(L, L, dtype=torch.float64)  # (vote, state)
                    for v in range(L):
                        mask_v = (voted == v) & act
                        if int(mask_v.sum()) > 0:
                            counts[v] = gamma[mask_v].sum(dim=0)
                    smooth = 1.5
                    p = (counts + smooth - 1.0) / (counts.sum(dim=0, keepdim=True) + L * (smooth - 1.0))
                    p = p.clamp(min=1e-6)
                    self.emit_logits[j].copy_(torch.log(p))
            return
        for j in range(self.num_labelers):
            act = active[:, j]
            count = int(act.sum())
            if count == 0:
                continue
            voted = votes[:, j].clamp(min=0)  # -1 abstains are masked by `act`
            posterior_on_vote = (
                torch.gather(gamma, 1, voted.unsqueeze(1)).squeeze(1) * act
            )
            correct_mass = float(posterior_on_vote.sum())
            accuracy = (correct_mass + alpha_prior - 1.0) / (
                count + alpha_prior + beta_prior - 2.0
            )
            accuracy = min(max(accuracy, accuracy_lower_bound), 1.0 - 1e-4)
            self._set_accuracy(j, accuracy)


    def _transition_m_step(self, emission_logp, alphas, betas, log_a, scale_e,
                           smoothing: float = 1.1) -> None:
        """Baum-Welch M-step for the transition matrix.

        Expected pairwise counts are normalized row-wise.  When
        ``respect_mask_in_transitions`` is set, only mask-allowed entries keep
        mass, so the expert graph acts as a hard support constraint while the
        remaining probabilities are estimated from the weak votes.
        """
        counts = self.expected_transitions(emission_logp, alphas, betas,
                                           log_a, scale_e)
        target = counts + (smoothing - 1.0)
        if self.respect_mask_in_transitions:
            target = target.masked_fill(~self.transition_mask, 0.0)
        target = target / target.sum(dim=1, keepdim=True).clamp(min=1e-12)
        if self.respect_mask_in_transitions:
            target = target.masked_fill(~self.transition_mask, 1e-12)
        target = target.clamp(min=1e-12)
        target = target / target.sum(dim=1, keepdim=True)
        self.transition_logits.copy_(torch.log(target))

    def fit_em(
        self,
        votes: torch.Tensor,
        iterations: int = 30,
        tau_start: float = 1.0,
        tau_end: float = 1.0,
        temporal: bool = True,
        verbose: bool = False,
        alpha_prior: float = 2.5,
        beta_prior: float = 1.5,
        forbidden_lr: float = 0.02,
        dep_lr: float = 0.02,
        schedule: str = "geometric",
        anneal_axis: str = "both",
    ) -> list[float]:
        """Baum-Welch style EM for labeler accuracies (DA-EM when tau > 1).

        E-step: forward-backward (or per-frame) posterior over states.
        M-step: closed-form per-labeler accuracy. Abstain propensities are
        fixed to their empirical rates (they are directly observable).
        """
        votes = votes.to(dtype=torch.long)
        active = votes != -1
        with torch.no_grad():
            p_emit = active.to(dtype=torch.float64).mean(dim=0).clamp(1e-4, 1.0 - 1e-4)
            self.abstain_logit.copy_(-torch.logit(p_emit))
        lower_bound = self.accuracy_min if self.accuracy_min is not None else 0.02
        forbidden_optimizer = (
            torch.optim.Adam([self.forbidden_param], lr=forbidden_lr)
            if self.learn_forbidden
            else None
        )
        transition_optimizer = (
            torch.optim.Adam([self.transition_logits], lr=forbidden_lr)
            if self.learn_transitions and not self.transition_em
            else None
        )
        dep_optimizer = (
            torch.optim.Adam([self.dep_logit], lr=dep_lr) if self.pairwise_dep else None
        )
        losses: list[float] = []
        for iteration in range(iterations):
            progress = iteration / max(iterations - 1, 1)
            if schedule == "geometric":
                tau = tau_start * (tau_end / tau_start) ** progress
            elif schedule == "linear":
                tau = tau_start + (tau_end - tau_start) * progress
            elif schedule == "step":
                if progress < 0.5:
                    tau = tau_start
                else:
                    local = (progress - 0.5) / 0.5
                    tau = tau_start + (tau_end - tau_start) * local
            else:
                raise ValueError(f"unknown schedule {schedule}")
            emission = self.sequence_emission(votes)  # (T, L)
            loss = -self.forward_logp(emission, tau, anneal_axis=anneal_axis)
            if (
                forbidden_optimizer is not None
                or transition_optimizer is not None
                or dep_optimizer is not None
            ):
                loss.backward(retain_graph=True)
                if forbidden_optimizer is not None:
                    forbidden_optimizer.step()
                if transition_optimizer is not None:
                    transition_optimizer.step()
                if dep_optimizer is not None:
                    dep_optimizer.step()
            with torch.no_grad():
                if temporal:
                    alphas, betas, log_a, scale_e = self._forward_backward(
                        emission, tau, anneal_axis=anneal_axis)
                    gamma = self._gamma_from(alphas, betas)
                else:
                    gamma = torch.softmax(emission / tau, dim=1)
                if self.learn_transitions and self.transition_em and temporal:
                    self._transition_m_step(emission, alphas, betas, log_a,
                                            scale_e)
                self._m_step(
                    votes,
                    gamma,
                    active,
                    lower_bound,
                    alpha_prior=alpha_prior,
                    beta_prior=beta_prior,
                )
            losses.append(float(loss.detach()))
            if verbose and (iteration % 10 == 0 or iteration == iterations - 1):
                soft = (
                    f" forbidden={float(F.softplus(self.forbidden_param)):.2f}"
                    if self.learn_forbidden
                    else ""
                )
                print(f"  iter {iteration}: loss={loss.item():.4f} tau={tau:.3f}{soft}")
        return losses

    def fit_gradient(
        self,
        votes: torch.Tensor,
        epochs: int = 200,
        lr: float = 0.05,
        tau_start: float = 1.0,
        tau_end: float = 1.0,
        coverage_reg: float = 0.0,
        verbose: bool = False,
    ) -> list[float]:
        """Gradient ascent on log P(V) (kept as an alternative to EM)."""
        votes = votes.to(dtype=torch.long)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        losses: list[float] = []
        for epoch in range(epochs):
            progress = epoch / max(epochs - 1, 1)
            tau = tau_start * (tau_end / tau_start) ** progress
            emission = self.sequence_emission(votes)  # (T, L)
            loss = -self.forward_logp(emission, tau)
            if coverage_reg > 0.0:
                p_emit, _ = self.labeler_probs()
                loss = loss - coverage_reg * torch.mean(p_emit)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
                print(f"  epoch {epoch}: loss={loss.item():.4f} tau={tau:.3f}")
        return losses


def build_transition_mask(
    num_states: int,
    edges: list[tuple[int, int]],
    self_loops: bool = True,
) -> torch.Tensor:
    """Adjacency (state-index edges) -> (L, L) boolean transition mask."""
    mask = torch.zeros(num_states, num_states, dtype=torch.bool)
    if self_loops:
        mask.fill_diagonal_(True)
    for src, dst in edges:
        if 0 <= src < num_states and 0 <= dst < num_states:
            mask[src, dst] = True
    return mask


def fit_and_decode(
    votes: torch.Tensor,
    transition_mask: torch.Tensor,
    *,
    method: str = "b1",
    iterations: int = 30,
    tau_start: float = 1.0,
    tau_end: float = 1.0,
    accuracy_min: float | None = None,
    stay_prob: float = 0.95,
    forbidden_prob: float = 0.0,
    residual_mode: str = "spread",
    stay_per_state: torch.Tensor | None = None,
    learn_forbidden: bool = False,
    forbidden_init: float = 8.0,
    forbidden_lr: float = 0.02,
    learn_transitions: bool = False,
    transition_stay_init: float = 0.9,
    transition_init_from_prior: bool = False,
    respect_mask_in_transitions: bool = False,
    transition_em: bool = False,
    pairwise_dep: bool = False,
    dep_init: float = 0.3,
    dep_lr: float = 0.02,
    alpha_prior: float = 2.5,
    beta_prior: float = 1.5,
    state_mask: torch.Tensor | None = None,
    emission: str = "symmetric",
    schedule: str = "geometric",
    anneal_axis: str = "both",
    seed: int = 0,
    verbose: bool = False,
) -> tuple[torch.Tensor, PWSSequenceModel]:
    """Train a PWS label model and decode; method in {b0, b1, b3}.

    b0: i.i.d. label model (no transitions), per-frame MAP decoding.
    b1: hard-mask constrained forward + Viterbi (default).
    b3: b1 + coverage/informativeness regularization.
    """
    torch.manual_seed(seed)
    T, M = votes.shape
    L = transition_mask.shape[0]
    if method == "b0":
        model = PWSSequenceModel(
            L,
            M,
            transition_mask,
            accuracy_min=accuracy_min,
            stay_prob=stay_prob,
            forbidden_prob=forbidden_prob,
            residual_mode=residual_mode,
            stay_per_state=stay_per_state,
            learn_forbidden=learn_forbidden,
            forbidden_init=forbidden_init,
            learn_transitions=learn_transitions,
            transition_stay_init=transition_stay_init,
            transition_init_from_prior=transition_init_from_prior,
            respect_mask_in_transitions=respect_mask_in_transitions,
            transition_em=transition_em,
            pairwise_dep=pairwise_dep,
            dep_init=dep_init,
            state_mask=state_mask,
            emission=emission,
        )
        model.fit_em(
            votes, iterations=iterations, tau_start=tau_start, tau_end=tau_end,
            temporal=False, verbose=verbose, alpha_prior=alpha_prior, beta_prior=beta_prior,
            forbidden_lr=forbidden_lr, dep_lr=dep_lr,
            schedule=schedule, anneal_axis=anneal_axis,
        )
        emission = model.sequence_emission(votes)
        return model.decode_iid(emission), model

    model = PWSSequenceModel(
        L,
        M,
        transition_mask,
        accuracy_min=accuracy_min,
        stay_prob=stay_prob,
        forbidden_prob=forbidden_prob,
        residual_mode=residual_mode,
        stay_per_state=stay_per_state,
        learn_forbidden=learn_forbidden,
        forbidden_init=forbidden_init,
        learn_transitions=learn_transitions,
        transition_stay_init=transition_stay_init,
        transition_init_from_prior=transition_init_from_prior,
        respect_mask_in_transitions=respect_mask_in_transitions,
        transition_em=transition_em,
        pairwise_dep=pairwise_dep,
        dep_init=dep_init,
        state_mask=state_mask,
        emission=emission,
    )
    model.fit_em(
        votes,
        iterations=iterations,
        tau_start=tau_start,
        tau_end=tau_end,
        temporal=True,
        verbose=verbose,
        alpha_prior=alpha_prior,
        beta_prior=beta_prior,
        forbidden_lr=forbidden_lr,
        dep_lr=dep_lr,
        schedule=schedule,
        anneal_axis=anneal_axis,
    )
    emission = model.sequence_emission(votes)
    return model.viterbi(emission), model
