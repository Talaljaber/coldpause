"""The neural models: a GRU, LSTM, TCN or Transformer that reads one session from start to end.

One session is a sequence of pauses. At each pause the network updates its memory with that pause's
inputs, and a small second network turns the memory and the inputs into the chance of a long pause.
"""
import numpy as np
import torch
from torch import nn

from features import TOP_TOOLS, user_weights

PIECE = 128    # long sessions are cut into pieces of this many pauses
BATCH = 32     # pieces per training step
DEFAULT = {"cell": "gru", "use_memory": True, "hidden": 64, "lr": 0.002, "epochs": 8, "user_weights": False,
           "whole_session": False}  # True: predict a session in one pass instead of in pieces


class TCN(nn.Module):
    """Five layers of convolution that look only backwards. Together they see the last 63 pauses."""

    def __init__(self, width, hidden, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        self.first = nn.Linear(width, hidden)
        self.dilations = dilations
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in dilations)
        self.wide = nn.ModuleList(nn.Conv1d(hidden, hidden, 3, dilation=d) for d in dilations)
        self.mix = nn.ModuleList(nn.Conv1d(hidden, hidden, 1) for _ in dilations)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        x = self.first(x)
        for d, norm, wide, mix in zip(self.dilations, self.norms, self.wide, self.mix):
            z = nn.functional.pad(norm(x).transpose(1, 2), (2 * d, 0))  # empty cells only on the left, so no future
            x = x + mix(self.drop(nn.functional.gelu(wide(z)))).transpose(1, 2)
        return x, None


class Transformer(nn.Module):
    """Two layers of attention. A mask stops each pause from looking at later ones."""

    def __init__(self, width, hidden):
        super().__init__()
        self.first = nn.Linear(width, hidden)
        self.place = nn.Embedding(PIECE, hidden)  # tells the network where in the piece a pause is
        layer = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, 0.2, "gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, x):
        n = x.shape[1]
        later = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)  # True above the diagonal: not allowed to look
        return self.layers(self.first(x) + self.place(torch.arange(n)), mask=later), None


def memory_layer(cell, width, hidden):
    if cell in ("gru", "lstm"):
        return {"gru": nn.GRU, "lstm": nn.LSTM}[cell](width, hidden, batch_first=True)
    return {"tcn": TCN, "transformer": Transformer}[cell](width, hidden)


class PauseNet(nn.Module):
    def __init__(self, n_numbers, cell, use_memory, hidden):
        super().__init__()
        width = 16 + n_numbers
        self.use_memory = use_memory
        self.tool = nn.Embedding(TOP_TOOLS + 1, 16)  # a table: tool id -> 16 learned numbers
        self.memory = memory_layer(cell, width, hidden)
        self.head = nn.Sequential(nn.Linear(hidden + width, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, tool, numbers):
        """tool: (sessions, pauses). numbers: (sessions, pauses, inputs). Returns one score per pause."""
        x = torch.cat([self.tool(tool), numbers], dim=-1)
        if self.use_memory:
            state, _ = self.memory(x)
        else:  # every pause becomes its own sequence of length 1, so nothing is remembered
            state, _ = self.memory(x.reshape(-1, 1, x.shape[-1]))
            state = state.reshape(x.shape[0], x.shape[1], -1)
        return self.head(torch.cat([state, x], dim=-1))[..., 0]


def pieces(table, wanted, length):
    """Row numbers of each session in round order, cut into pieces. Only sessions with wanted[row] = True."""
    order = np.lexsort((table["round"].to_numpy(), table["session"].to_numpy()))
    order = order[wanted[order]]
    session = table["session"].to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, session[1:] != session[:-1]])
    return [part[i:i + length] for part in np.split(order, starts[1:]) for i in range(0, len(part), length)]


def batches(parts, size):
    """Pads pieces of similar length into rectangles. Gives the row numbers and a mask of the real cells."""
    parts = sorted(parts, key=len)
    for i in range(0, len(parts), size):
        group = parts[i:i + size]
        rows = np.zeros((len(group), max(map(len, group))), int)
        real = np.zeros(rows.shape, bool)
        for j, part in enumerate(group):
            rows[j, :len(part)], real[j, :len(part)] = part, True
        yield rows, real


def fit_predict(inputs, X, settings, seed, predict_rows):
    """Trains on the fit users, then predicts predict_rows. Returns the predictions, the training loss of
    each epoch and the network. Labels of rows that are not counted or not fit users are never used."""
    s = {**DEFAULT, **settings}
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    use = inputs.fit & inputs.counted
    X = ((X - X[use].mean(0)) / (X[use].std(0) + 1e-6)).astype(np.float32)
    weight = user_weights(inputs.users, use) if s["user_weights"] else np.ones(len(X), np.float32)
    X, tool = torch.from_numpy(X), torch.from_numpy(inputs.tool.astype(np.int64))
    y, weight = torch.from_numpy(inputs.y.astype(np.float32)), torch.from_numpy(weight)

    net = PauseNet(X.shape[1], s["cell"], s["use_memory"], s["hidden"])
    optimiser = torch.optim.AdamW(net.parameters(), lr=s["lr"], weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, s["epochs"])
    training = [(rows, real & use[rows]) for rows, real in batches(pieces(inputs.table, inputs.fit, PIECE), BATCH)]
    training = [(rows, mask) for rows, mask in training if mask.any()]
    curve = []
    for _ in range(s["epochs"]):
        net.train()
        total = count = 0.0
        for i in random.permutation(len(training)):
            rows, mask = training[i]
            score, mask = net(tool[rows], X[rows]), torch.from_numpy(mask)
            each = nn.functional.binary_cross_entropy_with_logits(score[mask], y[rows][mask], reduction="none")
            loss = (each * weight[rows][mask]).mean()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            total, count = total + float(each.detach().sum()), count + len(each)
        schedule.step()
        curve.append(total / count)
    length = len(X) if s["whole_session"] else PIECE
    return predict(net, inputs, X, tool, predict_rows, length), curve, net


def predict(net, inputs, X, tool, predict_rows, session_length):
    p = np.full(len(inputs.y), np.nan)
    net.eval()
    with torch.no_grad():
        for rows, real in batches(pieces(inputs.table, predict_rows, session_length), 64):
            p[rows[real]] = torch.sigmoid(net(tool[rows], X[rows])).numpy()[real]
    return p
