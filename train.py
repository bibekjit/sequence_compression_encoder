import gc
import json
import os
import numpy as np
import pandas as pd
import torch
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
MAXLEN = 256
N_LAYERS = 6

INIT_LR = 1e-8
PEAK_LR = 1e-4
END_LR = 1e-8
BATCH_SIZE = 64
EPOCHS = 10
WARMUP_RATE = 0.05
SEEDS = [0, 42, 101]

DATA_FILE = "datasets/amazon_reviews_data.csv"
TOKENIZER_FILE = "tokenizer.pkl"
CKPT_DIR = "checkpoints"
RESULTS_DIR = "results"
CREATE_ENTAIL = False

DATA_NAME = os.path.splitext(os.path.basename(DATA_FILE))[0]
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, DATA_NAME), exist_ok=True)

df = pd.read_csv(DATA_FILE)

if not CREATE_ENTAIL:
    train_raw = df[df["split"] == "train"].values[:, :2]
    valid_raw = df[df["split"] == "valid"].values[:, :2]
    test_raw = df[df["split"] == "test"].values[:, :2]

    xval, yval = valid_raw[:, 0], valid_raw[:, 1].astype(np.int32)
    xtest, ytest = test_raw[:, 0], test_raw[:, 1].astype(np.int32)
else:
    train_raw = df[df["split"] == "train"].drop("split", axis=1)
    valid_raw = df[df["split"] == "valid"].drop("split", axis=1)
    test_raw = df[df["split"] == "test"].drop("split", axis=1)

print(f"--Data Loaded-- {DATA_NAME}")

tokenizer = BytePairEncodingTokenizer()
tokenizer.load_tokenizer(TOKENIZER_FILE)
tokenizer.maxlen = MAXLEN

if not CREATE_ENTAIL:
    xtrain = np.array([tokenizer.add_padding(tokenizer.tokenize(x)) for x in train_raw[:, 0]], dtype=np.int32)
    ytrain = train_raw[:, 1].astype(np.int32)
    xval = np.array([tokenizer.add_padding(tokenizer.tokenize(x)) for x in xval], dtype=np.int32)
    xtest = np.array([tokenizer.add_padding(tokenizer.tokenize(x)) for x in xtest], dtype=np.int32)
else:
    xtrain, ytrain = get_data(train_raw, tokenizer, MAXLEN)
    xval, yval = get_data(valid_raw, tokenizer, MAXLEN)
    xtest, ytest = get_data(test_raw, tokenizer, MAXLEN)

ytrain = check_labels(ytrain)
yval = check_labels(yval)
ytest = check_labels(ytest)

print("--Data Tokenized--")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VOCAB_SIZE = tokenizer.vocab_size
N_CLASSES = 1 if len(set(ytrain)) == 2 else len(set(ytrain))
LOSS_TYPE = "binary" if N_CLASSES == 1 else "multiclass"

valid_loader = create_tensor_data(xval, yval, batch=BATCH_SIZE * 2, device=device, shuffle=False)
test_loader = create_tensor_data(xtest, ytest, batch=BATCH_SIZE * 2, device=device, shuffle=False)


def build_encoders():
    return {
        "PosEmb": PosEmbEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
        "NoPE": NoPEEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
        "CABLE": CABLEEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
        "AliBi": ALiBiEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
        "RoPE": RoPEEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES),
        "CUST_K4S2": CompressionEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, 4, 2),
        "CUST_K8S2": CompressionEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, 8, 2),
        "CUST_K8S4": CompressionEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, 8, 4),
    }


for seed in SEEDS:
    reset_random_seeds(seed)
    train_loader = create_tensor_data(xtrain, ytrain, batch=BATCH_SIZE, device=device, shuffle=True)
    train_steps = len(train_loader) * EPOCHS

    metrics = {}
    logs = {}
    encoders = build_encoders()

    for name, model in encoders.items():
        reset_random_seeds(seed)

        lr_scheduler = CosineLRScheduler(
            train_steps,
            peak_lr=PEAK_LR,
            min_lr=END_LR,
            init_lr=INIT_LR,
            warmup_rate=WARMUP_RATE,
        )

        inp = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, MAXLEN))
        summary(model, input_data=inp)
        model = model.to(device)

        ckpt_file = os.path.join(CKPT_DIR, f"{name}_{DATA_NAME}_{seed}_{MAXLEN}.pt")
        print(f"Training -> {name} (seed={seed})")
        logs[name] = train_model((train_loader, valid_loader), model, LOSS_TYPE, lr_scheduler, EPOCHS, ckpt_file)

        model.load_state_dict(torch.load(ckpt_file, map_location=device))
        metrics[name] = run_inference(model, test_loader, ytest, LOSS_TYPE)
        print(metrics[name])

        metrics_path = os.path.join(RESULTS_DIR, DATA_NAME, f"metrics_{seed}_{MAXLEN}.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        logs_path = os.path.join(RESULTS_DIR, DATA_NAME, f"logs_{seed}_{MAXLEN}.json")
        with open(logs_path, "w") as f:
            json.dump(logs, f, indent=2)

        model.to("cpu")
        del model, lr_scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"--Metrics Saved for seed {seed}--")
