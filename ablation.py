import gc
import json
import os
import numpy as np
import pandas as pd
import torch
from torchinfo import summary
from custom_tokenizer import BytePairEncodingTokenizer
from models import CompressionEncoder, Conv1DEncoder, Avg1DEncoder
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
MAXLEN = 512
N_LAYERS = 6
KERNEL = 8
STRIDE = 4

INIT_LR = 1e-8
PEAK_LR = 1e-4
END_LR = 1e-8
BATCH_SIZE = 32
EPOCHS = 10
WARMUP_RATE = 0.05
SEEDS = [0, 42, 101]

DATA_FILE = "data/imdb_data.csv"
TOKENIZER_FILE = "tokenizer.pkl"
CKPT_DIR = "checkpoints"
RESULTS_DIR = "results"
CREATE_ENTAIL = False
INCLUDE_COMPRESSION_BASELINES = True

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


def build_ablation_models():
    models = {
        "Cust": CompressionEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, KERNEL, STRIDE),
        "Cust_PW": CompressionEncoder(
            D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, KERNEL, STRIDE, use_pos=False
        ),
        "Cust_WO": CompressionEncoder(
            D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, KERNEL, STRIDE, use_win_out=False
        ),
    }
    if INCLUDE_COMPRESSION_BASELINES:
        models["Avg"] = Avg1DEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, KERNEL, STRIDE)
        models["Conv"] = Conv1DEncoder(D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, KERNEL, STRIDE)
    return models


for seed in SEEDS:
    reset_random_seeds(seed)
    train_loader = create_tensor_data(xtrain, ytrain, batch=BATCH_SIZE, device=device, shuffle=True)
    train_steps = len(train_loader) * EPOCHS

    metrics = {}
    logs = {}
    encoders = build_ablation_models()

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

        ckpt_file = os.path.join(CKPT_DIR, f"{name}_{DATA_NAME}_K{KERNEL}S{STRIDE}_{seed}.pt")
        print(f"Training -> {name} (K={KERNEL}, S={STRIDE}, seed={seed})")
        logs[name] = train_model((train_loader, valid_loader), model, LOSS_TYPE, lr_scheduler, EPOCHS, ckpt_file)

        model.load_state_dict(torch.load(ckpt_file, map_location=device))
        metrics[name] = run_inference(model, test_loader, ytest, LOSS_TYPE)
        print(metrics[name])

        metrics_path = os.path.join(RESULTS_DIR, DATA_NAME, f"ablation_{seed}_K{KERNEL}S{STRIDE}.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        logs_path = os.path.join(RESULTS_DIR, DATA_NAME, f"ablation_logs_{seed}_K{KERNEL}S{STRIDE}.json")
        with open(logs_path, "w") as f:
            json.dump(logs, f, indent=2)

        model.to("cpu")
        del model, lr_scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"--Ablation Metrics Saved for seed {seed}--")
