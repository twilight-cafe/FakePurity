"""Sequence models on top of PyTorch: LSTM, GRU, Transformer, Mamba and xLSTM.

The window produced by preprocessing is read as a sequence: ``window=N`` gives ``N``
steps of the base features, and ``window=1`` is a sequence of length one.  That keeps
every architecture on the same input contract, so switching algorithms never changes
the request.

Only PyTorch is a dependency; the Mamba and xLSTM blocks are implemented here from
their published equations, because their reference packages need CUDA toolchains that
do not exist on every machine this server runs on.
"""

from __future__ import annotations

import base64
import json
import math
from typing import Any, Optional

import numpy as np

from ..errors import algorithm_unavailable, training_failed

TORCH_ALGORITHMS = ("lstm", "gru", "transformer", "mamba", "xlstm")


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:  # pragma: no cover - dependency is pinned
        return False
    return True


def resolve_device(preference: str) -> str:
    import torch

    if preference == "cpu":
        return "cpu"
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise algorithm_unavailable(
                "CUDA was requested but this machine has no usable CUDA device",
                "use device='cpu' or device='auto'",
            )
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _build_modules():
    import torch
    from torch import nn

    class LSTMNet(nn.Module):
        def __init__(self, features: int, classes: int, config: dict) -> None:
            super().__init__()
            hidden = int(config.get("hidden_size", 32))
            layers = int(config.get("num_layers", 1))
            bidirectional = bool(config.get("bidirectional", False))
            dropout = float(config.get("dropout", 0.0))
            self.rnn = nn.LSTM(
                features,
                hidden,
                num_layers=layers,
                batch_first=True,
                dropout=dropout if layers > 1 else 0.0,
                bidirectional=bidirectional,
            )
            width = hidden * (2 if bidirectional else 1)
            self.norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, classes)

        def forward(self, x):
            output, _ = self.rnn(x)
            return self.head(self.norm(output[:, -1, :]))

    class GRUNet(nn.Module):
        def __init__(self, features: int, classes: int, config: dict) -> None:
            super().__init__()
            hidden = int(config.get("hidden_size", 32))
            layers = int(config.get("num_layers", 1))
            bidirectional = bool(config.get("bidirectional", False))
            dropout = float(config.get("dropout", 0.0))
            self.rnn = nn.GRU(
                features,
                hidden,
                num_layers=layers,
                batch_first=True,
                dropout=dropout if layers > 1 else 0.0,
                bidirectional=bidirectional,
            )
            width = hidden * (2 if bidirectional else 1)
            self.norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, classes)

        def forward(self, x):
            output, _ = self.rnn(x)
            return self.head(self.norm(output[:, -1, :]))

    class PositionalEncoding(nn.Module):
        def __init__(self, width: int, limit: int = 512) -> None:
            super().__init__()
            positions = torch.arange(limit).unsqueeze(1)
            div = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
            encoding = torch.zeros(limit, width)
            encoding[:, 0::2] = torch.sin(positions * div)
            encoding[:, 1::2] = torch.cos(positions * div[: encoding[:, 1::2].shape[1]])
            self.register_buffer("encoding", encoding)

        def forward(self, x):
            return x + self.encoding[: x.shape[1]].unsqueeze(0)

    class TransformerNet(nn.Module):
        def __init__(self, features: int, classes: int, config: dict) -> None:
            super().__init__()
            hidden = int(config.get("hidden_size", 32))
            layers = int(config.get("num_layers", 1))
            dropout = float(config.get("dropout", 0.0))
            requested_heads = int(config.get("nhead", 4))
            heads = max(1, min(requested_heads, hidden))
            while hidden % heads != 0 and heads > 1:
                heads -= 1
            self.embed = nn.Linear(features, hidden)
            self.position = PositionalEncoding(hidden)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=heads,
                dim_feedforward=hidden * int(config.get("ff_multiplier", 4)),
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
            self.norm = nn.LayerNorm(hidden)
            self.head = nn.Linear(hidden, classes)

        def forward(self, x):
            hidden = self.position(self.embed(x))
            encoded = self.encoder(hidden)
            return self.head(self.norm(encoded.mean(dim=1)))

    class MambaBlock(nn.Module):
        """Selective state-space block with a per-channel timescale."""

        def __init__(self, width: int, config: dict) -> None:
            super().__init__()
            state = int(config.get("state_size", 16))
            conv_width = int(config.get("conv_width", 4))
            expand = int(config.get("expand", 2))
            inner = width * expand
            self.inner = inner
            self.state = state
            self.in_proj = nn.Linear(width, 2 * inner)
            self.conv = nn.Conv1d(inner, inner, conv_width, groups=inner, padding=conv_width - 1)
            self.x_proj = nn.Linear(inner, 2 * state)
            self.dt_proj = nn.Linear(inner, inner)
            self.a_log = nn.Parameter(torch.zeros(inner, state))
            self.d = nn.Parameter(torch.ones(inner))
            self.out_proj = nn.Linear(inner, width)
            self.norm = nn.LayerNorm(width)

        def forward(self, x):
            residual = x
            x = self.norm(x)
            value, gate = self.in_proj(x).chunk(2, dim=-1)
            length = value.shape[1]
            convolved = self.conv(value.transpose(1, 2))[:, :, :length].transpose(1, 2)
            value = torch.nn.functional.silu(convolved)
            delta = torch.nn.functional.softplus(self.dt_proj(value))
            b_c = self.x_proj(value)
            b, c = b_c[:, :, : self.state], b_c[:, :, self.state :]
            a = -torch.exp(self.a_log)
            hidden = torch.zeros(x.shape[0], self.inner, self.state, device=x.device, dtype=x.dtype)
            outputs = []
            for step in range(length):
                d_a = torch.exp(delta[:, step, :, None] * a[None, :, :])
                hidden = d_a * hidden + delta[:, step, :, None] * b[:, step, None, :] * value[:, step, :, None]
                outputs.append((hidden * c[:, step, None, :]).sum(-1))
            stacked = torch.stack(outputs, dim=1)
            stacked = stacked + value * self.d
            return residual + self.out_proj(stacked * torch.nn.functional.silu(gate))

    class MambaNet(nn.Module):
        def __init__(self, features: int, classes: int, config: dict) -> None:
            super().__init__()
            width = int(config.get("hidden_size", 32))
            layers = int(config.get("num_layers", 1))
            self.embed = nn.Linear(features, width)
            self.blocks = nn.ModuleList([MambaBlock(width, config) for _ in range(layers)])
            self.norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, classes)

        def forward(self, x):
            hidden = self.embed(x)
            for block in self.blocks:
                hidden = block(hidden)
            return self.head(self.norm(hidden).mean(dim=1))

    class MLSTMBlock(nn.Module):
        """Matrix-memory LSTM with exponential gating (the core of xLSTM)."""

        def __init__(self, width: int, config: dict) -> None:
            super().__init__()
            heads = int(config.get("heads", 2))
            heads = max(1, min(heads, width))
            while width % heads != 0 and heads > 1:
                heads -= 1
            self.heads = heads
            self.head_dim = width // heads
            self.norm = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width)
            self.input_gate = nn.Linear(width, heads)
            self.forget_gate = nn.Linear(width, heads)
            self.out = nn.Linear(width, width)
            self.ff = nn.Sequential(
                nn.Linear(width, width * int(config.get("ff_multiplier", 2))),
                nn.GELU(),
                nn.Linear(width * int(config.get("ff_multiplier", 2)), width),
            )
            self.ff_norm = nn.LayerNorm(width)

        def forward(self, x):
            residual = x
            normed = self.norm(x)
            batch, length, width = normed.shape
            q, k, v = self.qkv(normed).chunk(3, dim=-1)
            shape = (batch, length, self.heads, self.head_dim)
            q = q.view(shape)
            k = k.view(shape)
            v = v.view(shape)
            i_gate = torch.exp(torch.nn.functional.logsigmoid(self.input_gate(normed)))
            f_gate = torch.exp(torch.nn.functional.logsigmoid(self.forget_gate(normed)))
            memory = torch.zeros(
                batch, self.heads, self.head_dim, self.head_dim, device=x.device, dtype=x.dtype
            )
            normaliser = torch.zeros(batch, self.heads, self.head_dim, device=x.device, dtype=x.dtype)
            outputs = []
            for step in range(length):
                i_t = i_gate[:, step].unsqueeze(-1).unsqueeze(-1)
                f_t = f_gate[:, step].unsqueeze(-1).unsqueeze(-1)
                k_t = k[:, step]
                v_t = v[:, step]
                memory = f_t * memory + i_t * (k_t.unsqueeze(-1) * v_t.unsqueeze(-2))
                normaliser = f_t.squeeze(-1) * normaliser + i_t.squeeze(-1) * k_t
                numerator = torch.einsum("bhkd,bhd->bhk", memory, q[:, step])
                denominator = torch.einsum("bhk,bhk->bh", normaliser, q[:, step]).abs().clamp(min=1.0)
                outputs.append(numerator / denominator.unsqueeze(-1))
            stacked = torch.stack(outputs, dim=1).reshape(batch, length, width)
            hidden = residual + self.out(stacked)
            return hidden + self.ff(self.ff_norm(hidden))

    class XLSTMNet(nn.Module):
        def __init__(self, features: int, classes: int, config: dict) -> None:
            super().__init__()
            width = int(config.get("hidden_size", 32))
            layers = int(config.get("num_layers", 1))
            self.embed = nn.Linear(features, width)
            self.blocks = nn.ModuleList([MLSTMBlock(width, config) for _ in range(layers)])
            self.norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, classes)

        def forward(self, x):
            hidden = self.embed(x)
            for block in self.blocks:
                hidden = block(hidden)
            return self.head(self.norm(hidden[:, -1, :]))

    return {
        "lstm": LSTMNet,
        "gru": GRUNet,
        "transformer": TransformerNet,
        "mamba": MambaNet,
        "xlstm": XLSTMNet,
    }


class TorchEstimator:
    library = "torch"

    def __init__(
        self,
        algorithm: str,
        params: dict[str, Any],
        *,
        seed: int,
        threads: int,
        window: int = 1,
        device: str = "auto",
        layout: Optional[list[tuple[int, int]]] = None,
        channels: int = 0,
    ) -> None:
        if algorithm not in TORCH_ALGORITHMS:
            raise algorithm_unavailable(f"torch/{algorithm} is not implemented")
        self.algorithm = algorithm
        self.params = dict(params)
        self.seed = seed
        self.threads = threads
        self.window = max(1, int(window))
        self.layout = list(layout) if layout else None
        self.channels = int(channels)
        self.device = resolve_device(device)
        self._model = None
        self._n_features = 0
        self._n_classes = 0

    # -- helpers ---------------------------------------------------------
    def _reshape(self, X: np.ndarray):
        import torch

        array = np.asarray(X, dtype=np.float32)
        rows, width = array.shape
        if self.layout:
            if len(self.layout) != width:
                raise training_failed(
                    "the feature layout does not match the matrix",
                    f"{len(self.layout)} columns described, {width} received",
                )
            shaped = np.zeros((rows, self.window, self.channels), dtype=np.float32)
            for index, (position, channel) in enumerate(self.layout):
                shaped[:, position, channel] = array[:, index]
        else:
            if width % self.window != 0:
                raise training_failed(
                    "the feature count does not divide by the window",
                    f"{width} features, window {self.window}",
                )
            base = width // self.window
            shaped = array.reshape(rows, base, self.window).transpose(0, 2, 1)
        return torch.from_numpy(np.ascontiguousarray(shaped)).to(self.device)

    def _build(self, features: int, classes: int):
        modules = _build_modules()
        return modules[self.algorithm](features, classes, self.params).to(self.device)

    # -- protocol --------------------------------------------------------
    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> None:
        import torch

        torch.manual_seed(self.seed)
        np.random.seed(self.seed % (2**32 - 1))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        rows, width = np.asarray(X).shape
        self._n_features = self.channels if self.layout else width // self.window
        self._n_classes = int(max(y) + 1) if len(y) else 0
        tensor_x = self._reshape(X)
        tensor_y = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(self.device)
        tensor_w = (
            torch.from_numpy(np.asarray(sample_weight, dtype=np.float32)).to(self.device)
            if sample_weight is not None
            else None
        )
        model = self._build(self._n_features, self._n_classes)
        epochs = int(self.params.get("epochs", 60))
        batch_size = int(self.params.get("batch_size", 32))
        patience = int(self.params.get("patience", 8))
        clip = float(self.params.get("grad_clip", 1.0))
        learning_rate = float(self.params.get("learning_rate", 0.01))
        weight_decay = float(self.params.get("weight_decay", 0.0))
        choice = str(self.params.get("optimizer", "adam"))
        if choice == "adamw":
            optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        elif choice == "sgd":
            optimiser = torch.optim.SGD(
                model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay, nesterov=True
            )
        else:
            optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none" if tensor_w is not None else "mean")
        validation_loss = torch.nn.CrossEntropyLoss()

        holdout = 0
        if rows >= 10 and patience > 0:
            holdout = max(1, rows // 10)
        train_rows = rows - holdout
        best_state = None
        best_loss = float("inf")
        stalled = 0
        generator = torch.Generator().manual_seed(self.seed)
        for _epoch in range(epochs):
            model.train()
            order = torch.randperm(train_rows, generator=generator)
            for start in range(0, train_rows, batch_size):
                indices = order[start : start + batch_size]
                batch_x = tensor_x[indices]
                batch_y = tensor_y[indices]
                optimiser.zero_grad()
                logits = model(batch_x)
                loss = loss_fn(logits, batch_y)
                if tensor_w is not None:
                    batch_w = tensor_w[indices]
                    loss = (loss * batch_w).sum() / batch_w.sum().clamp_min(1e-12)
                loss.backward()
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimiser.step()
            if holdout:
                model.eval()
                with torch.no_grad():
                    hold_x = tensor_x[train_rows:]
                    hold_y = tensor_y[train_rows:]
                    validation = float(validation_loss(model(hold_x), hold_y).item())
                if validation < best_loss - 1e-9:
                    best_loss = validation
                    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                    stalled = 0
                else:
                    stalled += 1
                    if stalled >= patience:
                        break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self._model = model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            logits = self._model(self._reshape(X))
            return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(np.argmax(self.predict_proba(X), axis=1), dtype=int)

    # -- persistence -----------------------------------------------------
    def export(self) -> tuple[str, bytes]:
        state = self._model.state_dict()
        tensors: dict[str, Any] = {}
        for name, tensor in state.items():
            array = tensor.detach().cpu().numpy()
            tensors[name] = {
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "data": base64.b64encode(array.tobytes()).decode("ascii"),
            }
        document = {
            "spec": {
                "algorithm": self.algorithm,
                "params": self.params,
                "window": self.window,
                "features": self._n_features,
                "classes": self._n_classes,
                "layout": self.layout,
                "channels": self.channels,
            },
            "tensors": tensors,
        }
        return "torch", json.dumps(document, sort_keys=True).encode("utf-8")

    @classmethod
    def restore(cls, params: dict[str, Any], payload: bytes, *, device: str = "auto", threads: int = 1, seed: int = 0) -> "TorchEstimator":
        try:
            document = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise training_failed("the torch payload is not readable", str(exc)) from exc
        spec = document["spec"]
        estimator = cls(
            spec["algorithm"],
            spec.get("params", params),
            seed=seed,
            threads=threads,
            window=int(spec.get("window", 1)),
            device=device,
            layout=[tuple(item) for item in spec.get("layout") or []] or None,
            channels=int(spec.get("channels", 0)),
        )
        estimator._n_features = int(spec["features"])
        estimator._n_classes = int(spec["classes"])
        model = estimator._build(estimator._n_features, estimator._n_classes)
        import torch

        state = {}
        for name, entry in document["tensors"].items():
            array = np.frombuffer(base64.b64decode(entry["data"]), dtype=entry["dtype"]).copy()
            array = array.reshape(tuple(entry["shape"]))
            state[name] = torch.from_numpy(array)
        model.load_state_dict(state)
        model.eval()
        estimator._model = model
        return estimator
