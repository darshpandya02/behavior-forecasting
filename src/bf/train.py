"""Training loop shared by the three sequence models."""
import copy
import os

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .models import MODELS, enable_mc_dropout
from .windows import IGNORE, Windows

torch.set_num_threads(C.TORCH_THREADS)


def pick_device() -> torch.device:
    """CUDA if present, then the Apple GPU (MPS), then CPU. BF_DEVICE overrides (e.g. BF_DEVICE=cpu).

    MPS is 6-20x faster than 4 CPU threads for these models. Neither MPS nor CUDA kernels are bit-for-bit
    deterministic, so GPU reruns match to within noise rather than exactly.
    """
    if os.environ.get("BF_DEVICE"):
        return torch.device(os.environ["BF_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)        # also seeds every CUDA device
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def tensors(w: Windows, device=None):
    return tuple(torch.as_tensor(a).to(device or DEVICE) for a in (w.x, w.sod, w.wd, w.y))


def loss_on(model, w: Windows, bs: int = 1024, device=None) -> float:
    model.eval()
    x, s, d, y = tensors(w, device)
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(y), bs):
            logits = model(x[i:i + bs], s[i:i + bs], d[i:i + bs])
            yy = y[i:i + bs]
            tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yy.reshape(-1),
                                   ignore_index=IGNORE, reduction="sum").item()
            n += int((yy != IGNORE).sum().item())
    return tot / max(n, 1)


def fit(name: str, train: Windows, val: Windows | None, seed: int, epochs: int = 60, lr: float = 1e-3,
        bs: int = 128, patience: int = 6, model=None, weight_decay: float = 1e-2, verbose: bool = False,
        on_epoch=None, device=None):
    """Train (or continue training `model`). Early-stops on validation NLL and restores the best weights.

    With val=None the model is trained for exactly `epochs` epochs (used for per-user fine-tuning).
    on_epoch(epoch, val_nll, best_val_nll) is called after every validation pass (the tuner reports
    to Ray Tune from there).
    """
    device = device or DEVICE
    seed_all(seed)
    if model is None:
        model = MODELS[name]()
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    x, s, d, y = tensors(train, device)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, history = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(y), generator=g).to(device)
        for i in range(0, len(y), bs):
            b = perm[i:i + bs]
            logits = model(x[b], s[b], d[b])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[b].reshape(-1), ignore_index=IGNORE)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if val is None:
            continue
        v = loss_on(model, val, device=device)
        history.append(v)
        if verbose:
            print(f"  {name} seed {seed} epoch {ep + 1}: val nll {v:.4f}")
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if on_epoch is not None:
            on_epoch(ep + 1, v, best)
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_nll": float(best) if val is not None else None, "epochs_run": len(history) or epochs,
                   "val_history": history}


def predict(model, w: Windows, mc: int = 0, bs: int = 2048, seed: int = C.SEED):
    """Probabilities [n, K, V]. With mc > 0 returns (mean probs, per-sample probs [mc, n, K, V]).

    MC Dropout for the transformer runs on CPU because the MPS attention kernel does not implement
    dropout (CPU also keeps the samples exactly reproducible on CUDA machines); the TCN and LSTM sample
    on the default device.
    """
    from .models import Transformer
    dev = torch.device("cpu") if (mc and isinstance(model, Transformer)) else DEVICE
    model.to(dev)
    x, s, d = (torch.as_tensor(a).to(dev) for a in (w.x, w.sod, w.wd))

    def run():
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), bs):
                outs.append(torch.softmax(model(x[i:i + bs], s[i:i + bs], d[i:i + bs]), -1))
        return torch.cat(outs).cpu().numpy() if outs else np.zeros((0, w.y.shape[1], 24), np.float32)

    if mc == 0:
        model.eval()
        return run()
    torch.manual_seed(seed)
    enable_mc_dropout(model)
    samples = np.stack([run() for _ in range(mc)])
    model.eval()
    model.to(DEVICE)
    return samples.mean(0), samples
