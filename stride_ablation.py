import gc
import json
import os
import numpy as np
import pandas as pd
import torch
from torchinfo import summary
from custom_tokenizer import BytePairEncodingTokenizer
from models import CompressionEncoder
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

ABLATION_CONFIGS = {
    "CUST_K8S2": (8, 2),
    "CUST_K8S4": (8, 4),
}

INIT_LR = 1e-8
PEAK_LR = 1e-4
END_LR = 1e-8
BATCH_SIZE = 64
EPOCHS = 10
WARMUP_RATE = 0.05
SEED_ID = 0
SKIP_TRAIN_IF_CKPT_EXISTS = False

DATA_FILE = "data/yahoo_data.csv"
TOKENIZER_FILE = "tokenizer.pkl"
CKPT_DIR = "checkpoints"
RESULTS_DIR = "results"
CREATE_ENTAIL = False

DATA_NAME = os.path.splitext(os.path.basename(DATA_FILE))[0]
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, DATA_NAME), exist_ok=True)
OUTPUT_FILE = os.path.join(RESULTS_DIR, DATA_NAME, f"stride_ablation_{SEED_ID}_{MAXLEN}.json")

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

train_loader = create_tensor_data(xtrain, ytrain, batch=BATCH_SIZE, device=device, shuffle=True)
valid_loader = create_tensor_data(xval, yval, batch=BATCH_SIZE * 2, device=device, shuffle=False)
test_loader = create_tensor_data(xtest, ytest, batch=BATCH_SIZE * 2, device=device, shuffle=False)

TRAIN_STEPS = len(train_loader) * EPOCHS
VOCAB_SIZE = tokenizer.vocab_size
N_CLASSES = 1 if len(set(ytrain)) == 2 else len(set(ytrain))
LOSS_TYPE = "binary" if N_CLASSES == 1 else "multiclass"

METRICS = {}

for train_name, (k_train, s_train) in ABLATION_CONFIGS.items():
    reset_random_seeds(SEED_ID)
    ckpt_file = os.path.join(CKPT_DIR, f"{train_name}_{DATA_NAME}_{SEED_ID}_{MAXLEN}.pt")

    if not (SKIP_TRAIN_IF_CKPT_EXISTS and os.path.exists(ckpt_file)):
        model_train = CompressionEncoder(
            D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, k_train, s_train
        )

        inp = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, MAXLEN))
        summary(model_train, input_data=inp)
        model_train = model_train.to(device)

        lr_scheduler = CosineLRScheduler(
            TRAIN_STEPS,
            peak_lr=PEAK_LR,
            min_lr=END_LR,
            init_lr=INIT_LR,
            warmup_rate=WARMUP_RATE,
        )

        print(f"Training -> {train_name} (K={k_train}, S={s_train})")
        train_model((train_loader, valid_loader), model_train, LOSS_TYPE, lr_scheduler, EPOCHS, ckpt_file)

        model_train.to("cpu")
        del model_train, lr_scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print(f"--Skipping training for {train_name}, loading {ckpt_file}--")

    weights = torch.load(ckpt_file, map_location=device)
    train_key = f"train_{train_name}"
    METRICS[train_key] = {}

    eval_order = [train_name] + [m for m in ABLATION_CONFIGS if m != train_name]

    for eval_name in eval_order:
        k_eval, s_eval = ABLATION_CONFIGS[eval_name]
        eval_model = CompressionEncoder(
            D_MODEL, VOCAB_SIZE, MAXLEN, N_HEADS, FF_UNITS, N_LAYERS, N_CLASSES, k_eval, s_eval
        ).to(device)
        eval_model.load_state_dict(weights, strict=True)

        print(f"--Inference: Trained {train_name} -> Eval {eval_name} (K={k_eval}, S={s_eval})--")
        res = run_inference(eval_model, test_loader, ytest, LOSS_TYPE)
        METRICS[train_key][f"eval_{eval_name}"] = res
        print(f"   Acc: {res['accuracy']*100:.2f}% | Macro F1: {res['f1 macro']*100:.2f}%")

        eval_model.to("cpu")
        del eval_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del weights
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    with open(OUTPUT_FILE, "w") as f:
        json.dump(METRICS, f, indent=2)

print(f"\n=== Cross-Stride Ablation Summary ({DATA_NAME}, maxlen={MAXLEN}, seed={SEED_ID}) ===")
print(f"{'Trained On':<14} | {'Evaluated On':<14} | {'Acc (%)':>8} | {'Macro F1 (%)':>12}")
print("-" * 58)
for t_key, evals in METRICS.items():
    for e_key, m in evals.items():
        print(f"{t_key:<14} | {e_key:<14} | {m['accuracy']*100:8.2f} | {m['f1 macro']*100:12.2f}")
