import gc
import os
import random
import re
import time
import numpy as np
import spacy
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm.auto import tqdm


def reset_random_seeds(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_labels(x):
    if x.min() == 1:
        return x - 1
    return x


def get_metrics_dict(y_true, y_pred):
    is_standard_binary = len(set(y_true)) <= 2 and set(y_true).issubset({0, 1})
    avg = "binary" if is_standard_binary else "weighted"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1 macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def create_tensor_data(x, y, batch, device, shuffle=True):
    x_ = torch.tensor(x, dtype=torch.int32, device=device)
    y_ = torch.tensor(y, dtype=torch.int32, device=device)
    return DataLoader(TensorDataset(x_, y_), batch_size=batch, shuffle=shuffle)


def run_inference(model, loader, y_true, loss_type, device=None):
    preds = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch[0]
            if device is not None:
                x = x.to(device)
            pred = model(x)
            if loss_type == "multiclass":
                pred = torch.argmax(torch.softmax(pred, dim=-1), dim=1).cpu().numpy()
                preds.extend(pred)
            else:
                pred = (torch.sigmoid(pred).squeeze(-1) >= 0.5).int().cpu().numpy()
                if pred.ndim == 0:
                    preds.append(pred.item())
                else:
                    preds.extend(pred)
    return get_metrics_dict(y_true, preds)


class CosineLRScheduler:
    def __init__(self, total_steps, peak_lr=1e-4, min_lr=1e-8, init_lr=1e-8, warmup_rate=0.05):
        self.min_lr = min_lr
        self.init_lr = init_lr
        self.total_steps = total_steps
        self.warmup = max(1, int(total_steps * warmup_rate))
        self.decay = max(1, total_steps - self.warmup)
        self.warmup_lr = np.linspace(init_lr, peak_lr, self.warmup)
        self.max_lr = self.warmup_lr[-1]

    def __call__(self, step):
        if step <= self.warmup:
            lr = self.warmup_lr[step - 1]
        else:
            step = step - self.warmup
            lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1 + np.cos(step * np.pi / self.decay))
        return lr


def train_model(
    data,
    model,
    loss_type="binary",
    lr_scheduler=None,
    EPOCHS=10,
    file="saved_weights.pt",
    pause=None,
    weight_decay=0.01,
    grad_clip=1.0,
    use_bf16=False,
    device=None,
    early_stopping=2,
):
    if device is None:
        device = next(model.parameters()).device

    use_amp = use_bf16 and device.type == "cuda"
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=weight_decay,
        fused=(device.type == "cuda"),
    )

    if loss_type == "multiclass":
        loss_fn = nn.CrossEntropyLoss()
    elif loss_type == "binary":
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    train, valid = data
    step = 1
    best_val_loss = float("inf")
    epochs_no_improve = 0

    history = {
        "train_loss": [],
        "valid_loss": [],
        "best_val_loss": None,
        "best_epoch": None,
        "epoch_train_sec": [],
        "train_samples_per_sec": [],
        "peak_vram_mb": 0.0,
    }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for e in range(1, EPOCHS + 1):
        print(f"{e}/{EPOCHS}")
        model.train()
        total_loss = 0.0
        total_samples = 0

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for batch in tqdm(train, leave=False):
            if lr_scheduler is not None:
                opt.param_groups[0]["lr"] = lr_scheduler(step)

            opt.zero_grad(set_to_none=True)

            x, y = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if loss_type == "multiclass":
                y = y.long()
            else:
                y = y.float().unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(x)
                batch_loss = loss_fn(pred, y)

            batch_loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            bs = x.size(0)
            total_loss += batch_loss.item() * bs
            total_samples += bs
            step += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_sec = time.perf_counter() - t0

        train_loss = total_loss / total_samples
        sps = total_samples / train_sec
        history["train_loss"].append(train_loss)
        history["epoch_train_sec"].append(train_sec)
        history["train_samples_per_sec"].append(sps)
        print(f"Train Loss = {train_loss:.4f} | {train_sec:.1f}s ({sps:.0f} samples/s)")

        model.eval()
        val_total_loss = 0.0
        val_samples = 0

        with torch.no_grad():
            for batch in valid:
                x, y = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                if loss_type == "multiclass":
                    y = y.long()
                else:
                    y = y.float().unsqueeze(1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pred = model(x)
                    batch_loss = loss_fn(pred, y)

                bs = x.size(0)
                val_total_loss += batch_loss.item() * bs
                val_samples += bs

        val_loss = val_total_loss / val_samples
        history["valid_loss"].append(val_loss)
        print(f"Val Loss = {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history["best_val_loss"] = best_val_loss
            history["best_epoch"] = e
            epochs_no_improve = 0
            torch.save(model.state_dict(), file)
            print("--weights saved")
        else:
            epochs_no_improve += 1

        print()

        if early_stopping is not None and epochs_no_improve >= early_stopping:
            print(f"--early stopping triggered at epoch {e} (best epoch: {history['best_epoch']})")
            break

        if pause is not None:
            time.sleep(pause)

    if device.type == "cuda":
        history["peak_vram_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"Peak VRAM = {history['peak_vram_mb']:.1f} MB")

    return history


_NLP = None


def get_nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load(
            "en_core_web_sm",
            disable=["tagger", "parser", "ner", "lemmatizer", "attribute_ruler"],
        )
    return _NLP


HEX = re.compile(r"&#x[0-9A-Fa-f]+;")
DEC = re.compile(r"&#\d+;")
ASCII = re.compile(r"[^\x00-\x7F]+")
URL = re.compile(r"http\S+|www\S+")
ESCAPES = re.compile(r"[\n\t\r]+")


def clean_regex_only(text):
    x = str(text).lower()
    x = x.replace("&amp;", "&").replace("<br />", "")
    x = HEX.sub("", x)
    x = DEC.sub("'", x)
    x = ASCII.sub("'", x)
    x = ESCAPES.sub(" ", x)
    x = URL.sub("LINK", x)
    return x.strip()


def preprocess(text, nlp=None):
    if nlp is None:
        nlp = get_nlp()
    clean_text = clean_regex_only(text)
    sent = nlp.tokenizer(clean_text)
    return " ".join([tok.text for tok in sent])


def apply_preprocess(X):
    nlp = get_nlp()
    return [preprocess(sent, nlp) for sent in tqdm(X)]


def get_data(data, tokenizer, maxlen=128):
    tokenizer.maxlen = maxlen // 2

    prem = apply_preprocess(data["premise"])
    hyp = apply_preprocess(data["hypothesis"])
    label = data["label"]

    prem = [tokenizer.tokenize(x) for x in prem]
    hyp = [tokenizer.tokenize(x) for x in hyp]

    stack = [
        (p + h[1:], l)
        for p, h, l in zip(prem, hyp, label)
        if len(p) <= maxlen and len(h) <= maxlen
    ]

    tokenizer.maxlen = maxlen

    X = np.array([tokenizer.add_padding(x[0]) for x in stack], dtype=np.int32)
    Y = np.array([x[1] for x in stack], dtype=np.int32)
    return X, Y


def profile_model(
    model_fn,
    batch_size=32,
    seq_len=512,
    vocab_size=30522,
    num_classes=2,
    warmup=3,
    steps=15,
    use_amp=False,
    device="cuda",
):
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2)

    model = optimizer = scaler = x = y = logits = loss = None
    try:
        model = model_fn().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        criterion = nn.CrossEntropyLoss()

        x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        y = torch.randint(0, num_classes, (batch_size,), device=device)

        model.train()
        for _ in range(warmup):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        torch.cuda.synchronize()
        train_sec = (time.perf_counter() - t0) / steps
        train_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        model.eval()
        optimizer = scaler = logits = loss = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        with torch.inference_mode():
            for _ in range(warmup):
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    _ = model(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    _ = model(x)
            torch.cuda.synchronize()
        infer_sec = (time.perf_counter() - t0) / steps
        infer_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        return {
            "status": "ok",
            "params": sum(p.numel() for p in model.parameters()),
            "train_ms_step": round(train_sec * 1000, 2),
            "train_samples_s": round(batch_size / train_sec, 1),
            "train_vram_mb": round(train_vram_mb, 1),
            "infer_ms_step": round(infer_sec * 1000, 2),
            "infer_vram_mb": round(infer_vram_mb, 1),
        }

    except torch.cuda.OutOfMemoryError:
        return {"status": "OOM"}

    finally:
        model = optimizer = scaler = x = y = logits = loss = None
        gc.collect()
        torch.cuda.empty_cache()
