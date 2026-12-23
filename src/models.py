"""Neural models. The hybrid circuit is written in PennyLane and trained by backpropagation."""
import numpy as np
import pennylane as qml
import torch
from torch import nn

NQ = 4


def circuit_ops(angles, w, p=0.0):
    """Data re-uploading ansatz: (RY encoding, trainable Rot, ring of CNOTs) x depth.
    With p > 0 a depolarising channel follows every gate on every qubit it touches."""
    def noise(wires):
        if p > 0:
            for q in wires:
                qml.DepolarizingChannel(p, wires=q)
    for layer in range(w.shape[0]):
        for q in range(NQ):
            qml.RY(angles[..., q], wires=q); noise([q])
        for q in range(NQ):
            qml.Rot(w[layer, q, 0], w[layer, q, 1], w[layer, q, 2], wires=q); noise([q])
        for q in range(NQ):
            t = (q + 1) % NQ
            qml.CNOT(wires=[q, t]); noise([q, t])


_dev = qml.device("default.qubit", wires=NQ)
_mixed = qml.device("default.mixed", wires=NQ)


@qml.qnode(_dev, interface="torch", diff_method="backprop")
def pure_circuit(angles, w):
    circuit_ops(angles, w)
    return [qml.expval(qml.PauliZ(q)) for q in range(NQ)]


@qml.qnode(_mixed, interface="torch")
def noisy_probs(angles, w, p):
    circuit_ops(angles, w, p)
    return qml.probs(wires=range(NQ))


SIGNS = torch.tensor([[1 - 2*((b >> (NQ - 1 - q)) & 1) for q in range(NQ)] for b in range(2**NQ)],
                     dtype=torch.float64)


class Hybrid(nn.Module):
    def __init__(self, nf, depth=2):
        super().__init__()
        self.enc, self.dec = nn.Linear(nf, NQ), nn.Linear(NQ, 1)
        self.w = nn.Parameter(torch.rand(depth, NQ, 3) * 2 * np.pi)

    def angles(self, x):
        return np.pi * torch.tanh(self.enc(x))

    def forward(self, x):
        z = torch.stack(pure_circuit(self.angles(x), self.w), -1).to(x.dtype)
        return self.dec(z).squeeze(-1)

    @torch.no_grad()
    def forward_noisy(self, x, p=0.0, shots=None, rng=None):
        out = []
        for xb in x.split(2048):
            pr = noisy_probs(self.angles(xb), self.w, p).double().clamp(min=0)
            pr = pr / pr.sum(-1, keepdim=True)
            if shots:
                pr = torch.from_numpy(rng.multinomial(shots, pr.numpy()) / shots)
            out.append(self.dec((pr @ SIGNS).to(x.dtype)).squeeze(-1))
        return torch.cat(out)


class ClassicalSwap(nn.Module):
    """The hybrid model with its circuit replaced by a 24-parameter classical layer."""
    def __init__(self, nf):
        super().__init__()
        self.enc, self.mid, self.dec = nn.Linear(nf, NQ), nn.Linear(NQ, NQ), nn.Linear(NQ, 1)
        self.scale = nn.Parameter(torch.ones(NQ))

    def forward(self, x):
        return self.dec(torch.tanh(self.mid(self.scale * torch.tanh(self.enc(x))))).squeeze(-1)


class NoCircuit(nn.Module):
    """The hybrid model with its circuit removed."""
    def __init__(self, nf):
        super().__init__()
        self.enc, self.dec = nn.Linear(nf, NQ), nn.Linear(NQ, 1)

    def forward(self, x):
        return self.dec(torch.tanh(self.enc(x))).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, nf, hidden=5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LSTM(nn.Module):
    """One LSTM layer over 168 hourly inputs; target-hour features join at the output layer."""
    def __init__(self, nf, hidden=16):
        super().__init__()
        self.lstm, self.head = nn.LSTM(1, hidden, batch_first=True), nn.Linear(hidden + nf, 1)

    def forward(self, seq, x):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], x], 1)).squeeze(-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
