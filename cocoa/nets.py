"""
Fully connected networks, as a single network or as an ensemble of independent members.

The ensemble stores the weights of all members in batched tensors, so one forward
pass evaluates every member with a batched matrix product. The members share no
parameters, and each member's loss only reaches its own weights.
"""

import math

import torch
import torch.nn as nn

ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}


class EnsembleLinear(nn.Module):
    """Linear layer with independent weights for every member, x: [M, B, n_in]."""

    def __init__(self, n_in: int, n_out: int, members: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(members, n_in, n_out))
        self.bias = nn.Parameter(torch.empty(members, 1, n_out))
        # same initialisation as torch.nn.Linear, independently for every member
        bound = 1.0 / math.sqrt(n_in)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleMLP(nn.Module):
    """
    MLP with `layers` hidden layers of `units` nodes, for `members` independent members.
    Input [B, n_in], output [M, B, n_out].
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        layers: int = 4,
        units: int = 128,
        members: int = 1,
        activation: str = "gelu",
    ):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
        self.members = members
        dims = [n_in] + [units] * layers
        blocks = []
        for a, b in zip(dims[:-1], dims[1:]):
            blocks += [EnsembleLinear(a, b, members), ACTIVATIONS[activation]()]
        blocks.append(EnsembleLinear(dims[-1], n_out, members))
        self.net = nn.Sequential(*blocks)

    @property
    def last(self) -> EnsembleLinear:
        return self.net[-1]

    def forward(self, x, outputs=None):
        """
        All outputs, or only the first `outputs` of them, e.g. outputs=1 for the mean of
        the surrogate. The hidden layers are the same, the last layer then only computes
        the requested columns.
        """
        h = self.net[:-1](x.unsqueeze(0).expand(self.members, *x.shape))
        if outputs is None:
            return self.last(h)
        return torch.baddbmm(
            self.last.bias[..., :outputs], h, self.last.weight[..., :outputs]
        )


@torch.no_grad()
def predict(
    net: nn.Module, x: torch.Tensor, chunk: int = 65536, outputs=None
) -> torch.Tensor:
    """Evaluate the network in chunks of points, output [M, N, n_out] on the input device."""
    net.eval()
    return torch.cat(
        [net(x[s : s + chunk], outputs) for s in range(0, len(x), chunk)], dim=1
    )
