"""
Torch layers for concept-structured networks (pure PyTorch, no optional deps).

The course reference ``neural_lib62.py`` relies on the third-party
``sparselinear`` package, which in turn needs the ``torch_sparse`` extension
(that fails to install on several platforms).  The only piece that is really
needed — a linear layer restricted to a fixed set of edges — is re-implemented
here, together with the project's architectural modification: a
**concept-wise attention head** (``ConceptAttentionHead``).
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
from torch import nn

# Concept networks have at most a few hundred effective weights.  Multi-threaded
# kernels buy nothing here and were unstable on some torch / arm64 builds.
torch.set_num_threads(1)


class MaskedSparseLinear(nn.Linear):
    """Linear layer whose weight matrix is zero outside a fixed edge set.

    Parameters
    ----------
    connectivity:
        ``(in_index, out_index)`` pairs — the only allowed edges.  The mask is
        stored in the ``(out, in)`` layout of ``nn.Linear.weight``; gradients
        through masked entries are exactly zero, so the sparsity pattern (the
        covering relation of the concept lattice) is preserved by training.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        connectivity: Sequence[Tuple[int, int]],
        bias: bool = False,
    ):
        super().__init__(in_features, out_features, bias=bias)
        pairs = torch.as_tensor([tuple(e) for e in connectivity], dtype=torch.long)
        if pairs.numel() == 0:
            raise ValueError("connectivity must contain at least one edge")
        pairs = pairs.reshape(-1, 2)
        if (int(pairs.min()) < 0 or int(pairs[:, 0].max()) >= in_features
                or int(pairs[:, 1].max()) >= out_features):
            raise ValueError("connectivity indices out of range")
        mask = torch.zeros(out_features, in_features, dtype=torch.bool)
        mask[pairs[:, 1], pairs[:, 0]] = True
        self.register_buffer("mask", mask)
        with torch.no_grad():
            self.weight.mul_(mask)

    # -- forward ------------------------------------------------------------- #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.weight * self.mask, self.bias)

    # -- edge access --------------------------------------------------------- #
    @property
    def n_connections(self) -> int:
        return int(self.mask.sum().item())

    @torch.no_grad()
    def edge_weights(self) -> Dict[Tuple[int, int], float]:
        """Live weights as ``{(in_index, out_index): value}``."""
        w = self.weight * self.mask
        return {
            (int(i), int(o)): float(w[o, i])
            for o, i in self.mask.nonzero(as_tuple=False).tolist()
        }

    @torch.no_grad()
    def weight_matrix(self) -> torch.Tensor:
        """Dense ``(out, in)`` weight tensor with zeros outside the edge set."""
        return (self.weight * self.mask).detach().clone()

    @torch.no_grad()
    def set_edge_weights(self, values: Dict[Tuple[int, int], float]) -> None:
        """Overwrite every edge weight (non-listed edges are set to zero)."""
        w = torch.zeros_like(self.weight)
        for (i, o), v in values.items():
            if not bool(self.mask[o, i]):
                raise ValueError(f"({i}, {o}) is not an edge of this layer")
            w[o, i] = float(v)
        self.weight.copy_(w)


class ConceptAttentionHead(nn.Module):
    """Concept-wise attention head — the project's architectural modification.

    The standard Neural FCA output layer is a fixed sparse projection of the
    concept activations::

        logits = U^T h,            U[k, c] initialised with purity_k(C_c)

    i.e. every concept contributes to every class with an *object-independent*
    weight.  The attention head re-weights the concept contributions *per
    object* before the projection::

        prior  = softmax(v)                    # learnable, one logit per concept
        alpha  = h * prior / sum(h * prior)    # attention over the ACTIVE concepts
        logits = U^T (alpha * h)

    Interpretability is preserved: ``alpha_i`` is a per-object distribution
    over concept neurons ("which concepts did the network listen to for this
    patient?") and ``U`` keeps its conditional-probability reading.  The only
    extra parameters are the ``N`` attention logits.  An object that activates
    no concept gets ``alpha = 0`` (uniform class probabilities).
    """

    def __init__(
        self,
        n_concepts: int,
        n_classes: int,
        connectivity: Sequence[Tuple[int, int]],
    ):
        super().__init__()
        self.n_concepts = n_concepts
        self.n_classes = n_classes
        self.projection = MaskedSparseLinear(n_concepts, n_classes, connectivity)
        self.attention_logit = nn.Parameter(torch.zeros(n_concepts))
        self.last_attention: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        prior = torch.softmax(self.attention_logit, dim=0)
        w = h * prior
        alpha = w / (w.sum(dim=1, keepdim=True) + 1e-9)
        self.last_attention = alpha.detach()
        return self.projection(alpha * h)
