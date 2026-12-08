"""Fine-tune BioBERT for disease mentions with Hugging Face Transformers: one training run per seed.

In notebook 01 BioBERT was a fixed source of vectors, and only the Spark NLP tagger on top of it learned.
Here BioBERT itself is trained on the task, with one small linear layer on top. That is "fine-tuning".
The training loop is written out in plain PyTorch, so that every step can be read:
forward pass, loss, backward pass, update.

Everything about a run was fixed in writing before the first run (7 Dec 2026): the model, the settings
below, the five seeds, and how the epoch is chosen. A real run therefore has no options except its seed.

    python finetune_ner.py --seed 7        # one of the five runs: 7, 17, 27, 37, 47

What a run does:
  1. trains for ten epochs on the training file;
  2. after every epoch tags the development file and computes the strict F1 with scoring.py;
  3. keeps the weights of the epoch with the best F1 on the development file;
  4. at the very end tags the test file once with those weights.
Nothing is scored on the test file here: the predicted tags are stored, and notebook 03 scores them
with the same code as every other system (scoring.py).

The result of a run is one file, results/finetune/seed_07.json: the settings, the versions of the libraries,
the log of every epoch, the epoch that was kept, and the predicted tags for both files. The weights go to
models/finetune/seed_07/ (not in Git).

A finished seed is never run again or changed: if its result file exists, the script says so and stops.
A run that is stopped before its end leaves no result file and starts from the beginning the next time.

A trial is a short try-out that checks the code and measures the time. It uses a seed that is not one of
the five and a part of the training file, it never reads the test file, and it writes into a folder of its own:

    python finetune_ner.py --trial --seed 1 --train-sentences 1000 --epochs 2 --out /some/folder
"""
import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import BertForTokenClassification, BertTokenizer

import scoring                  # the scoring functions of the project (no Spark needed)

# The library prints a long report whenever a model is loaded, with the folder of the model on this computer
# in it, and a progress bar. Both are switched off; load_model gives the content of the report back instead.
transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()

# ---------------------------------------------------------------------------------------------------------
# What is fixed
# ---------------------------------------------------------------------------------------------------------

# The model on the Hugging Face Hub, and the exact state of its repository ("revision") that we use.
# It holds the same BioBERT weights as Spark NLP's biobert_pubmed_base_cased (checked on 7 Dec 2026).
MODEL = "dmis-lab/biobert-base-cased-v1.1"
REVISION = "924f12e0c3db7f156a765ad53fb6b11e7afedbc8"
MODEL_FILES = ["config.json", "vocab.txt", "pytorch_model.bin"]

SEEDS = (7, 17, 27, 37, 47)     # the five training runs; seed 7 is the one for the table
LEARNING_RATE = 3e-5            # the largest size of a correction; BERT is fine-tuned with small ones
WEIGHT_DECAY = 0.01             # pulls the weights a little towards zero at every update
WARMUP_SHARE = 0.1              # the learning rate rises over the first 10% of the updates, then falls to zero
BATCH_SIZE = 16                 # sentences per update
EPOCHS = 10                     # passes over the training file
CLIP = 1.0                      # the largest allowed length of the gradient
MAX_PIECES = 512                # BERT cannot read more word pieces than this in one sentence

SETTINGS = {"model": MODEL, "revision": REVISION,
            "head": "one linear layer on BERT's output, for the three tags; dropout 0.1 as in the model",
            "tag_of_a_token": "on its first word piece; the other pieces are left out of the loss",
            "optimizer": "AdamW (betas 0.9 and 0.999, eps 1e-8)",
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "no_weight_decay_for": ["bias", "LayerNorm.weight"],
            "warmup_share": WARMUP_SHARE, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "clip": CLIP,
            "max_word_pieces": MAX_PIECES,
            "epoch_kept": "the best strict F1 on the development file; the earlier epoch if two are equal"}

TAGS = ["O", "B-Disease", "I-Disease"]                              # the model works with numbers: 0, 1, 2
TAG_NUMBER = {tag: number for number, tag in enumerate(TAGS)}
IGNORE = -100                   # a label with this value is left out of the loss (PyTorch's convention)

# Folders, seen from the folder in which the script or the notebook runs (the repository folder).
CORPUS = Path("data") / "ncbi_disease"          # the corpus files that notebook 01 downloads
RESULTS = Path("results") / "finetune"          # one result file per seed
WEIGHTS = Path("models") / "finetune"           # the weights of the kept epoch, one folder per seed


# ---------------------------------------------------------------------------------------------------------
# The model and the tokenizer
# ---------------------------------------------------------------------------------------------------------

def model_folder():
    """The folder of the model on this computer. The first call downloads it (436 MB); later calls need no network."""
    from huggingface_hub import snapshot_download
    wanted = {"repo_id": MODEL, "revision": REVISION, "allow_patterns": MODEL_FILES}
    try:
        # Look only on the disk. This asks nothing of the internet, so a slow connection cannot stall it.
        folder = Path(snapshot_download(**wanted, local_files_only=True))
        if all((folder / name).exists() for name in MODEL_FILES):
            return str(folder)
    except Exception:           # not on the disk yet
        pass
    # The one download. token=False: without an account, nothing personal is sent.
    return snapshot_download(**wanted, token=False)


def load_tokenizer():
    """The tokenizer that cuts tokens into BioBERT's word pieces."""
    # do_lower_case=False matters. This model is "cased": it was trained on text with capitals. Its repository
    # has no settings file for the tokenizer, and the library's default would turn every letter into lower case
    # without a word ("APC" would become "apc"). So we say it ourselves, and check it.
    tokenizer = BertTokenizer.from_pretrained(model_folder(), do_lower_case=False)
    assert tokenizer.convert_ids_to_tokens(tokenizer(["APC"], is_split_into_words=True)["input_ids"])[1:-1] == ["AP", "##C"], \
        "the tokenizer does not keep capitals"
    return tokenizer


def load_model(with_report=False):
    """BioBERT with a new linear layer on top: for every word piece, three scores (one per tag).
    with_report=True also returns what the library found while loading (new and unused parts of the model)."""
    # The weights of BioBERT come from the downloaded file. The linear layer ("classifier") is not in that file:
    # it starts with random numbers, drawn with the seed that is set at this moment.
    model, report = BertForTokenClassification.from_pretrained(
        model_folder(), num_labels=len(TAGS),
        id2label=dict(enumerate(TAGS)), label2id=TAG_NUMBER, output_loading_info=True)
    return (model, report) if with_report else model


def pick_device():
    """Where the computation runs: the Mac's GPU ("mps"), a CUDA GPU, or the processor."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ---------------------------------------------------------------------------------------------------------
# From sentences to the numbers that the model reads
# ---------------------------------------------------------------------------------------------------------

def encode(tokenizer, all_tokens, all_tags=None):
    """Sentences (lists of tokens) -> one dictionary per sentence:
         piece_ids     the numbers of its word pieces, with [CLS] in front and [SEP] at the end
         first_pieces  for every token, the place of its first word piece in piece_ids
         labels        for every word piece the number of its tag, or IGNORE
    The tag of a token sits on its first word piece. All other places get IGNORE."""
    # Example: the token "polyposis" is cut into "p", "##oly", "##po", "##sis". Its tag B-Disease goes on "p".
    encoded = tokenizer(all_tokens, is_split_into_words=True)        # all sentences at once
    examples = []
    for number, tokens in enumerate(all_tokens):
        piece_ids = encoded["input_ids"][number]
        token_of_piece = encoded.word_ids(number)        # for every piece the number of its token; None for [CLS], [SEP]
        first_pieces = [place for place, token in enumerate(token_of_piece)
                        if token is not None and token != token_of_piece[place - 1]]
        assert len(first_pieces) == len(tokens), f"sentence {number}: a token without a word piece"
        assert len(piece_ids) <= MAX_PIECES, f"sentence {number}: {len(piece_ids)} word pieces, more than {MAX_PIECES}"
        labels = [IGNORE] * len(piece_ids)
        if all_tags is not None:
            for place, tag in zip(first_pieces, all_tags[number]):
                labels[place] = TAG_NUMBER[tag]
        examples.append({"piece_ids": piece_ids, "first_pieces": first_pieces, "labels": labels})
    return examples


def make_batch(examples, device, pad=0):
    """Several encoded sentences -> three tensors of the same shape [sentences, longest sentence]:
    the piece numbers, a mask (1 = a real piece, 0 = filling), and the labels."""
    # Sentences differ in length, a tensor is a rectangle. So the shorter ones are filled up at the end:
    # with the piece [PAD] (number 0), mask 0 (the model does not look there) and label IGNORE.
    longest = max(len(example["piece_ids"]) for example in examples)
    piece_ids, mask, labels = [], [], []
    for example in examples:
        length = len(example["piece_ids"])
        filling = longest - length
        piece_ids.append(example["piece_ids"] + [pad] * filling)
        mask.append([1] * length + [0] * filling)
        labels.append(example["labels"] + [IGNORE] * filling)
    return (torch.tensor(piece_ids, device=device), torch.tensor(mask, device=device),
            torch.tensor(labels, device=device))


def loss_of(logits, labels):
    """How wrong the scores are: the cross-entropy between the scores and the right tags.
    logits has the shape [sentences, pieces, 3]; places whose label is IGNORE do not count."""
    return torch.nn.functional.cross_entropy(logits.view(-1, len(TAGS)), labels.view(-1), ignore_index=IGNORE)


@torch.no_grad()                # no gradients are needed for predictions: faster, less memory
def predict_tags(model, examples, device, batch_size=64):
    """The model's tags for every sentence: one list of tags per sentence, one tag per token."""
    model.eval()                # switches dropout off: predictions do not depend on chance
    all_predicted = []
    for start in range(0, len(examples), batch_size):
        part = examples[start:start + batch_size]
        piece_ids, mask, labels = make_batch(part, device)
        logits = model(input_ids=piece_ids, attention_mask=mask).logits      # [sentences, pieces, 3]
        best = logits.argmax(dim=-1).cpu().tolist()                          # per piece: the tag with the highest score
        for example, row in zip(part, best):
            # The prediction of a token is the prediction at its first word piece.
            all_predicted.append([TAGS[row[place]] for place in example["first_pieces"]])
    return all_predicted


def strict_scores_of(predicted_tags, annotated):
    """Predicted tags of a file -> (precision, recall, F1), strict, with the functions of scoring.py."""
    correct, predicted, gold = scoring.count_run(scoring.tags_run(predicted_tags), annotated)
    if predicted.sum() == 0:    # at the very start a model may predict no mention at all
        return 0.0, 0.0, 0.0
    return tuple(float(value) for value in scoring.strict_scores(correct, predicted, gold))


# ---------------------------------------------------------------------------------------------------------
# One training run
# ---------------------------------------------------------------------------------------------------------

def learning_rate_factor(step, warmup_steps, total_steps):
    """The share of the learning rate that is used at one update: it rises in a straight line from 0 to 1
    during the warm-up and then falls in a straight line to 0 at the last update."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


def keep_awake():
    """On a Mac: keep the computer from falling asleep while a run works. Returns the helper process, or None."""
    if platform.system() == "Darwin" and shutil.which("caffeinate"):
        return subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    return None


def tags_of(result, file):
    """The predicted tags that a result holds for a file ("devel" or "test"): one list of tags per sentence."""
    return [line.split() for line in result["predicted_tags"][file]]


def train_one_seed(seed, trial=None, folder=None):
    """One training run, from the downloaded BioBERT to the predicted tags. Returns the result as a dictionary.

    seed    one of the five fixed seeds. If its result file exists, the result is read and nothing is trained.
    trial   None for a real run. For a try-out: {"train_sentences": 1000, "epochs": 2}; then the seed must not
            be one of the five, the test file is not read, and folder says where the result goes."""
    # ---- Which kind of run is this, and is it done already? ----
    if trial is None:
        if seed not in SEEDS:
            raise ValueError(f"The seeds of the real runs are fixed: {SEEDS}. For a try-out use trial=...")
        if folder is not None:
            raise ValueError("A real run writes into results/finetune; folder belongs to a trial.")
        folder, epochs, settings = RESULTS, EPOCHS, dict(SETTINGS)
    else:
        if seed in SEEDS:
            raise ValueError(f"A trial must not use one of the five seeds {SEEDS}.")
        if folder is None or Path(folder).resolve() == RESULTS.resolve():
            raise ValueError("A trial needs a folder of its own for its result.")
        epochs = trial["epochs"]
        settings = dict(SETTINGS, epochs=epochs, trial=dict(trial))
    target = Path(folder) / f"seed_{seed:02d}.json"

    if target.exists():
        result = json.loads(target.read_text(encoding="utf-8"))
        if result.get("settings") != settings or result.get("seed") != seed:
            raise RuntimeError(f"{target} was made with other settings. Nothing was changed.")
        print(f"seed {seed}: finished on {result['finished']} (epoch {result['epoch_kept']} kept, "
              f"strict F1 on the development file {result['dev_f1_of_the_kept_epoch']:.4f}). "
              f"Nothing to do, nothing was changed.", flush=True)
        return result

    # ---- The data ----
    tokenizer = load_tokenizer()
    train_tokens, train_tags, train_annotated = scoring.read_corpus(CORPUS / "train.tsv")
    dev_tokens, dev_tags, dev_annotated = scoring.read_corpus(CORPUS / "devel.tsv")
    if trial is not None:
        train_tokens, train_tags = train_tokens[:trial["train_sentences"]], train_tags[:trial["train_sentences"]]
    train = encode(tokenizer, train_tokens, train_tags)
    dev = encode(tokenizer, dev_tokens)

    # ---- The seed ----
    # It fixes the random numbers of this run: the start values of the new linear layer, the order of the
    # sentences, and which connections dropout switches off. (On a GPU two runs with the same seed can still
    # differ a little, because some operations there do not add numbers up in a fixed order.)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    shuffler = torch.Generator().manual_seed(seed)      # a random source of its own for the order of the sentences

    device = pick_device()
    model = load_model().to(device)

    # ---- The optimizer and the plan for the learning rate ----
    # AdamW changes every weight a little after each batch. Weight decay is applied to the large weight
    # tables, and by the usual practice not to the bias values and the normalisation layers.
    with_decay = [p for name, p in model.named_parameters() if "bias" not in name and "LayerNorm" not in name]
    without_decay = [p for name, p in model.named_parameters() if "bias" in name or "LayerNorm" in name]
    optimizer = torch.optim.AdamW([{"params": with_decay, "weight_decay": WEIGHT_DECAY},
                                   {"params": without_decay, "weight_decay": 0.0}],
                                  lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE       # the number of batches, rounded up
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(WARMUP_SHARE * total_steps)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, warmup_steps, total_steps))

    print(f"seed {seed}: {len(train):,} training sentences, {steps_per_epoch} updates per epoch, {epochs} epochs, "
          f"on '{device}'" + (" | TRIAL" if trial is not None else ""), flush=True)
    started = time.strftime("%Y-%m-%d %H:%M")
    clock = time.time()
    helper = keep_awake()
    log = []                    # one entry per epoch
    best_f1, epoch_kept, kept_weights = -1.0, None, None
    try:
        for epoch in range(1, epochs + 1):
            epoch_clock = time.time()
            model.train()       # switches dropout on
            order = torch.randperm(len(train), generator=shuffler).tolist()     # a new order of the sentences
            losses = []
            for start in range(0, len(order), BATCH_SIZE):
                batch = [train[number] for number in order[start:start + BATCH_SIZE]]
                piece_ids, mask, labels = make_batch(batch, device)

                logits = model(input_ids=piece_ids, attention_mask=mask).logits   # forward pass: three scores per piece
                loss = loss_of(logits, labels)                                    # how wrong they are, as one number
                loss.backward()                                                   # backward pass: the gradient of every weight
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)          # an unusually large gradient is cut back
                optimizer.step()                                                  # the update: every weight moves a little
                schedule.step()                                                   # the learning rate for the next update
                optimizer.zero_grad()                                             # clear the gradients for the next batch
                losses.append(loss.item())

            # After the epoch: the development file, scored strictly.
            precision, recall, f1 = strict_scores_of(predict_tags(model, dev, device), dev_annotated)
            entry = {"epoch": epoch, "training_loss": round(sum(losses) / len(losses), 5),
                     "dev_precision": round(precision, 4), "dev_recall": round(recall, 4), "dev_f1": round(f1, 4),
                     "seconds": round(time.time() - epoch_clock, 1)}
            log.append(entry)
            kept = f1 > best_f1                         # strictly higher: of two equal epochs the earlier one stays
            if kept:
                best_f1, epoch_kept = f1, epoch
                # A copy of all weights in the main memory, so that we can go back to this epoch at the end.
                kept_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            print(f"  epoch {epoch:2d}/{epochs} | training loss {entry['training_loss']:.4f} | development file: "
                  f"precision {precision:.4f} recall {recall:.4f} F1 {f1:.4f}{'  <- best so far' if kept else ''} | "
                  f"{entry['seconds']:.0f} s", flush=True)

        # ---- The end of the run: back to the kept epoch, and the final tags ----
        model.load_state_dict(kept_weights)
        predicted = {"devel": predict_tags(model, dev, device)}
        dev_f1_again = strict_scores_of(predicted["devel"], dev_annotated)[2]
        if trial is None:
            # The test file is read only now, and tagged once. It is not scored here.
            test_tokens, test_tags, test_annotated = scoring.read_corpus(CORPUS / "test.tsv")
            predicted["test"] = predict_tags(model, encode(tokenizer, test_tokens), device)
            weights_folder = WEIGHTS / f"seed_{seed:02d}"
            try:
                model.save_pretrained(weights_folder)   # the weights of the kept epoch (about 430 MB; not in Git)
                tokenizer.save_pretrained(weights_folder)
            except OSError as problem:                  # a full disk, for example. The tags are the result: keep them.
                print(f"  the weights could not be saved ({problem}); the result of the run is kept", flush=True)
                weights_folder = None
        else:
            weights_folder = None
    finally:
        if helper is not None:
            helper.terminate()  # the Mac may sleep again
    del model, optimizer, kept_weights                  # give the memory back before the next run
    if device == "mps":
        torch.mps.empty_cache()

    result = {"system": "BioBERT fine-tuned with Hugging Face Transformers", "seed": seed,
              "settings": settings,
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "transformers": transformers.__version__, "tokenizers": version("tokenizers"),
                           "numpy": np.__version__},
              "device": device, "platform": platform.platform(),
              "training_sentences": len(train), "updates": total_steps, "warmup_updates": warmup_steps,
              "started": started, "finished": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - clock),
              "epochs": log, "epoch_kept": epoch_kept, "dev_f1_of_the_kept_epoch": best_f1,
              "dev_f1_after_loading_the_kept_weights": dev_f1_again,
              "weights_folder": str(weights_folder) if weights_folder else None,
              # One line of text per sentence: its tags, separated by spaces.
              "predicted_tags": {file: [" ".join(tags) for tags in lists] for file, lists in predicted.items()}}

    # Written last, and in one move: a result file that exists is a finished run.
    target.parent.mkdir(parents=True, exist_ok=True)
    unfinished = target.with_suffix(".json.part")
    unfinished.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    unfinished.rename(target)
    print(f"seed {seed}: done in {result['seconds'] / 60:.1f} minutes. Kept: epoch {epoch_kept}, strict F1 on the "
          f"development file {best_f1:.4f}. Result: {target}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="One fine-tuning run of BioBERT on the NCBI Disease corpus.")
    parser.add_argument("--seed", type=int, required=True, help=f"a real run: one of {SEEDS}")
    parser.add_argument("--trial", action="store_true", help="a short try-out; never reads the test file")
    parser.add_argument("--train-sentences", type=int, help="trial only: how many training sentences")
    parser.add_argument("--epochs", type=int, help="trial only: how many epochs")
    parser.add_argument("--out", help="trial only: the folder for the result")
    args = parser.parse_args()
    try:
        if args.trial:
            if args.out is None:
                parser.error("--trial needs --out")
            train_one_seed(args.seed, folder=args.out,
                           trial={"train_sentences": args.train_sentences or 1000, "epochs": args.epochs or 2})
        else:
            if args.train_sentences or args.epochs or args.out:
                parser.error("--train-sentences, --epochs and --out belong to --trial. A real run has fixed settings.")
            train_one_seed(args.seed)
    except (ValueError, RuntimeError) as problem:       # a refused run: say why, without a page of traceback
        raise SystemExit(str(problem))


if __name__ == "__main__":
    main()
