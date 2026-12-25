import gc
import json
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from torchinfo import summary
from custom_tokenizer import BytePairEncodingTokenizer
from models import (
    PosEmbEncoder,
    NoPEEncoder,
    CABLEEncoder,
    ALiBiEncoder,
    RoPEEncoder,
    CompressionEncoder,
)
from utils import (
    CosineLRScheduler,
    train_model,
    get_data,
    reset_random_seeds,
    check_labels,
    create_tensor_data,
    run_inference,
)


D_MODEL = 256
N_HEADS = 4
FF_UNITS = 1024
MAXLEN = 64
N_LAYERS = 6
EXTRAPOLATE = [MAXLEN * 1, MAXLEN * 2, MAXLEN * 4, MAXLEN * 8]
EXTEND_POSEMB = True

INIT_LR = 1e-8
PEAK_LR = 1e-4
END_LR = 1e-8
BATCH_SIZE = 32
EPOCHS = 10
WARMUP_RATE = 0.05
SEED_ID = 0

DATA_FILE = "data/imdb_data.csv"
TOKENIZER_FILE = "tokenizer.pkl"
CKPT_DIR = "checkpoints"
RESULTS_DIR = "results"
CREATE_ENTAIL = False

DATA_NAME = os.path.splitext(os.path.basename(DATA_FILE))[0]
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, DATA_NAME), exist_ok=True)
OUTPUT_FILE = os.path.join(RESULTS_DIR, DATA_NAME, f"extrapolation_{SEED_ID}.json")

df = pd.read_csv(DATA_FILE)

if not CREATE_ENTAIL:
    train_raw = df[df["split"] == "train"].values[:, :2]
    valid_raw = df[df["split"] == "valid"].values[:, :2]
    test_raw = df[df["split"] == "test"].values[:, :2]

    xval_text, yval = valid_raw[:, 0], valid_raw[:, 1].astype(np.int32)
    xtest_text, ytest = test_raw[:, 0], test_raw[:, 1].astype(np.int32)
else:
    train_raw = df[df["split"] == "train"].drop("split", axis=1)
    valid_raw = df[df["split"] == "valid"].drop("split", axis=1)
    test_raw = df[df["split"] == "test"].drop("split", axis=1)

print(f"--Data Loaded-- {DATA_NAME}")

tokenizer = BytePairEncodingTokenizer()
tokenizer.load_tokenizer(TOKENIZER_FILE)

if not CREATE_ENTAIL:
    tokenizer.maxlen = MAXLEN
    xtrain = np.array([tokenizer.add_padding(tokenizer.tokenize(x)) for x in train_raw[:, 0]], dtype=np.int32)
    ytrain = train_raw[:, 1].astype(np.int32)
    xval = np.array([tokenizer.add_padding(tokenizer.tokenize(x)) for x in xval_text], dtype=np.int32)

    tokenizer.maxlen = EXTRAPOLATE[-1]
    xtest = np.array([tokenizer.add_padding(tokenizer.tokenize(x)) for x in xtest_text], dtype=np.int32)
else:
    xtrain, ytrain = get_data(train_raw, tokenizer, MAXLEN)
    xval, yval = get_data(valid_raw, tokenizer, MAXLEN)
    xtest, ytest = get_data(test_raw, tokenizer, EXTRAPOLATE[-1])

tokenizer.maxlen = MAXLEN
ytrain = check_labels(ytrain)
yval = check_labels(yval)
ytest = check_labels(ytest)

print("--Data Tokenized--")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader = create_tensor_data(xtrain, ytrain, batch=BATCH_SIZE, device=device, shuffle=True)
valid_loader = create_tensor_data(xval, yval, batch=BATCH_SIZE, device=device, shuffle=False)

TRAIN_STEPS = len(train_loader) * EPOCHS
VOCAB_SIZE = tokenizer.vocab_size
N_CLASSES = 1 if len(set(ytrain)) == 2 else len(set(ytrain))
LOSS_TYPE = "binary" if N_CLASSES == 1 else "multiclass"

POSEMB_MAXLEN = EXTRAPOLATE[-1] if EXTEND_POSEMB else MAXLEN

reset_random_seeds(SEED_ID)
ENCODERS = {
    "PosEmb": PosEmbEncoder(D_MODEL, VOCAB_SIZE, POSEMB_MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
    "NoPE": NoPEEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
    "CABLE": CABLEEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
    "AliBi": ALiBiEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
    "RoPE": RoPEEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
    "CUST_K4S2": CompressionEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, 4, 2),
    "CUST_K8S2": CompressionEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, 8, 2),
    "CUST_K8S4": CompressionEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, 8, 4),
}

METRICS = {}

for name, model in ENCODERS.items():
    reset_random_seeds(SEED_ID)

    lr_scheduler = CosineLRScheduler(
        TRAIN_STEPS,
        peak_lr=PEAK_LR,
        min_lr=END_LR,
        init_lr=INIT_LR,
        warmup_rate=WARMUP_RATE,
    )

    inp = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, MAXLEN))
    summary(model, input_data=inp)
    model = model.to(device)

    ckpt_file = os.path.join(CKPT_DIR, f"{name}_{DATA_NAME}_extrap_{SEED_ID}.pt")
    print(f"Training -> {name} (maxlen={MAXLEN})")
    train_model((train_loader, valid_loader), model, LOSS_TYPE, lr_scheduler, EPOCHS, ckpt_file)

    model.load_state_dict(torch.load(ckpt_file, map_location=device))
    print(f"--Running Extrapolation Inference for {name}--")
    METRICS[name] = {}

    for test_len in EXTRAPOLATE:
        try:
            slice_loader = DataLoader(
                TensorDataset(torch.tensor(xtest[:, :test_len], dtype=torch.int32)),
                batch_size=BATCH_SIZE,
                shuffle=False,
            )
            res = run_inference(model, slice_loader, ytest, LOSS_TYPE, device=device)
            METRICS[name][str(test_len)] = {
                "accuracy": res["accuracy"],
                "f1": res["f1"],
                "f1 macro": res["f1 macro"],
            }
            print(f"  L={test_len:<3} -> acc={res['accuracy']:.4f}, f1={res['f1']:.4f}")
        except (IndexError, RuntimeError) as e:
            METRICS[name][str(test_len)] = {"accuracy": None, "f1": None, "f1 macro": None}
            print(f"  L={test_len:<3} -> skipped ({type(e).__name__}: {e})")

    with open(OUTPUT_FILE, "w") as f:
        json.dump(METRICS, f, indent=2)

    model.to("cpu")
    del model, lr_scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

print(f"--All Extrapolation Metrics Saved to {OUTPUT_FILE}--")
