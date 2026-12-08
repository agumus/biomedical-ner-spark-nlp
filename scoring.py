"""The scoring functions of the project, in one place.

Every notebook imports them from here, so that every system is scored by exactly the same code.

Words used throughout:
  tokens      the words and signs of one sentence, as a list
  tags        one tag per token: "B-Disease" (a mention begins), "I-Disease" (it goes on), "O" (no disease)
  position    a mention as a pair (start, end): it covers the tokens start, start + 1, ..., end - 1
  annotated   for every sentence of a file, the set of positions that the annotators marked (also called "gold")
  run         the predictions of one system on one file: a pandas table with one row per sentence, whose row
              label is the number of the sentence in the file. Its columns:
                predicted   the set of predicted positions
                not_found   texts that a language model returned but that are not in the sentence
                readable    False if a language model's answer could not be read
                stray_rest  True if a language model wrote something after its JSON object
                seconds     the time the sentence took (nan for the tagger, which is not timed per sentence)

Nothing in this file needs Spark.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from medgemma_ner import read_answer, read_sentences


# ---------------------------------------------------------------------------------------------------------
# From tags and from answers to positions
# ---------------------------------------------------------------------------------------------------------

def spans(tags):
    """Tags of one sentence -> list of (start, end) positions of the mentions."""
    # Example: ["O", "B-Disease", "I-Disease", "O"] -> [(1, 3)]. tokens[start:end] are the tokens of the mention.
    found = []
    start = None                                             # None = we are not inside a mention
    for position, tag in enumerate(list(tags) + ["O"]):      # the extra "O" closes a mention at the very end
        if start is not None and not tag.startswith("I-"):   # an open mention ends here
            found.append((start, position))
            start = None
        if tag.startswith("B-"):                             # a new mention begins here
            start = position
    return found


def read_corpus(path):
    """A corpus file -> (all_tokens, all_tags, annotated), three lists with one entry per sentence."""
    sentences = read_sentences(path)                                         # a sentence = a list of (token, tag)
    all_tokens = [[token for token, tag in sentence] for sentence in sentences]
    all_tags = [[tag for token, tag in sentence] for sentence in sentences]
    annotated = [set(spans(tags)) for tags in all_tags]                      # the annotated mentions as sets of positions
    return all_tokens, all_tags, annotated


def find_mention(tokens, mention):
    """All places where the words of the mention stand in the token list, as (start, end)."""
    # Example: tokens = ["the", "breast", "cancer", "gene"] and mention = "breast cancer" -> [(1, 3)].
    words = mention.split()
    places = []
    if len(words) == 0:                                      # an empty mention stands nowhere
        return places
    for start in range(len(tokens) - len(words) + 1):        # slide a window of len(words) tokens over the sentence
        if tokens[start:start + len(words)] == words:
            places.append((start, start + len(words)))
    return places


def place_in_order(tokens, mentions):
    """Place the mentions of one answer in the sentence, one after the other.
    Returns the set of positions, and the list of mentions that could not be placed."""
    # The model is asked to list the mentions in the order in which they appear.
    # So each mention is looked for behind the end of the mention placed before it.
    positions = []
    not_found = []
    cursor = 0                                               # the end of the mention placed last
    for mention in mentions:
        places = [place for place in find_mention(tokens, mention) if place not in positions]   # free places
        later = [place for place in places if place[0] >= cursor]                               # at or behind the cursor
        if len(later) > 0:
            chosen = later[0]                                # the normal case
        elif len(places) > 0:
            chosen = places[0]                               # the model did not keep the order: the first free place
        else:
            not_found.append(mention)                        # not in the sentence, or all its places are taken
            continue
        positions.append(chosen)
        cursor = chosen[1]
    return set(positions), not_found


def every_place_rule(tokens, mentions):
    """The rule written down before the MedGemma 2 runs: every place where a mention stands counts.
    Kept so that both rules can be reported side by side (notebook 02)."""
    positions = set()
    not_found = []
    for mention in mentions:
        places = find_mention(tokens, mention)
        if len(places) == 0:
            not_found.append(mention)
        positions.update(places)
    return positions, not_found


# ---------------------------------------------------------------------------------------------------------
# The predictions of a system as a "run" (see the top of this file)
# ---------------------------------------------------------------------------------------------------------

def read_medgemma_run(answers_file, all_tokens, rule=place_in_order):
    """A file of MedGemma 2 answers -> a run. rule turns a list of mentions into positions."""
    rows = []
    for line in Path(answers_file).read_text(encoding="utf-8").splitlines():
        if line.strip() == "":
            continue
        answer = json.loads(line)                            # the record of one sentence
        number = answer["i"]                                 # its number in the file
        try:
            mentions, rest = read_answer(answer.get("raw") or "")
            readable = True
        except (ValueError, KeyError):                       # no JSON object in the answer
            mentions, rest, readable = [], "", False         # counts as "no mention", as fixed before the runs
        predicted, not_found = rule(all_tokens[number], mentions)
        rows.append({"i": number, "predicted": predicted, "not_found": not_found,
                     "readable": readable, "stray_rest": rest != "", "seconds": answer["seconds"]})
    return pd.DataFrame(rows).set_index("i").sort_index()


def tagger_run(frame, all_tokens, all_tags):
    """The tagger's predictions -> a run, in the order of the corpus file.

    frame is a pandas table with the columns tokens, gold and pred: one row per sentence, as Spark returned
    them. Spark does not promise the order of the file, so each sentence is looked up by its text."""
    by_text = {}                                             # sentence text -> list of (annotated tags, predicted tags)
    for tokens, gold_tags, pred_tags in zip(frame["tokens"], frame["gold"], frame["pred"]):
        by_text.setdefault(" ".join(tokens), []).append((list(gold_tags), list(pred_tags)))

    rows = []
    for number in range(len(all_tokens)):
        candidates = by_text.get(" ".join(all_tokens[number]), [])
        # Safety check: the tags that Spark holds for this sentence must be the tags of the file.
        # (Two sentences can have the same text; then the one with the same annotated tags is taken.)
        matching = [pred_tags for gold_tags, pred_tags in candidates if gold_tags == all_tags[number]]
        assert len(matching) > 0, f"sentence {number} does not line up with the corpus file"
        # A tagger gives every token a tag, so nothing can be "not found" or "unreadable".
        rows.append({"i": number, "predicted": set(spans(matching[0])), "not_found": [],
                     "readable": True, "stray_rest": False, "seconds": float("nan")})
    return pd.DataFrame(rows).set_index("i")


def tagger_tags(frame, all_tokens, all_tags):
    """The tagger's predicted tags, one list per sentence, in the order of the corpus file.

    The same look-up as in tagger_run, but the tags themselves are returned and not the positions.
    Used to keep a tagger's predictions in a plain file (save_tagger_predictions.py)."""
    by_text = {}                                             # sentence text -> list of (annotated tags, predicted tags)
    for tokens, gold_tags, pred_tags in zip(frame["tokens"], frame["gold"], frame["pred"]):
        by_text.setdefault(" ".join(tokens), []).append((list(gold_tags), list(pred_tags)))

    predicted_tags = []
    for number in range(len(all_tokens)):
        candidates = by_text.get(" ".join(all_tokens[number]), [])
        matching = [pred_tags for gold_tags, pred_tags in candidates if gold_tags == all_tags[number]]
        assert len(matching) > 0, f"sentence {number} does not line up with the corpus file"
        predicted_tags.append(matching[0])
    return predicted_tags


def tags_run(predicted_tags):
    """Predicted tags, one list per sentence in the order of the corpus file -> a run.

    For every system that gives each token a tag and whose predictions are kept as tags: the two taggers
    (results/predictions/) and the fine-tuned model (results/finetune/)."""
    rows = []
    for number, tags in enumerate(predicted_tags):
        rows.append({"i": number, "predicted": set(spans(tags)), "not_found": [],
                     "readable": True, "stray_rest": False, "seconds": float("nan")})
    return pd.DataFrame(rows).set_index("i")


# ---------------------------------------------------------------------------------------------------------
# Strict scores: a predicted mention is correct only if its start and its end equal an annotated mention
# ---------------------------------------------------------------------------------------------------------

def count_run(run, annotated):
    """Per sentence of a run: correct, predicted and annotated mentions, as three arrays."""
    correct, predicted, gold = [], [], []
    for number, row in run.iterrows():
        correct.append(len(annotated[number] & row["predicted"]))            # in both sets = exactly right
        predicted.append(len(row["predicted"]) + len(row["not_found"]))      # what could not be placed is a wrong prediction
        gold.append(len(annotated[number]))
    return np.array(correct), np.array(predicted), np.array(gold)


def strict_scores(correct, predicted, gold):
    """The three arrays of count_run -> (precision, recall, F1)."""
    precision = correct.sum() / predicted.sum()              # of all predicted mentions, the share that is correct
    recall = correct.sum() / gold.sum()                      # of all annotated mentions, the share that was found
    f1 = 2 * correct.sum() / (predicted.sum() + gold.sum())  # their harmonic mean, written with counts
    return precision, recall, f1


def bootstrap_interval(correct, predicted, gold, draws=2000, seed=7):
    """The 95% interval of the F1, from drawing the sentences again and again."""
    random_numbers = np.random.default_rng(seed)             # fixed seed: the same draws in every run
    count = len(correct)
    values = []
    for draw in range(draws):
        chosen = random_numbers.integers(0, count, size=count)       # as many sentence numbers as there are sentences, with repetition
        values.append(2 * correct[chosen].sum() / (predicted[chosen].sum() + gold[chosen].sum()))
    return np.percentile(values, [2.5, 97.5])                # the middle 95% of the values


def paired_difference(run_a, run_b, annotated, draws=2000, seed=7):
    """F1 of run_a minus F1 of run_b on the same sentences, with the 95% interval of the difference."""
    a_correct, a_predicted, a_gold = count_run(run_a, annotated)
    b_correct, b_predicted, b_gold = count_run(run_b, annotated)
    random_numbers = np.random.default_rng(seed)
    count = len(a_correct)

    # "Paired": in every draw the same drawn sentences are used for both systems.
    differences = []
    for draw in range(draws):
        chosen = random_numbers.integers(0, count, size=count)
        f1_a = 2 * a_correct[chosen].sum() / (a_predicted[chosen].sum() + a_gold[chosen].sum())
        f1_b = 2 * b_correct[chosen].sum() / (b_predicted[chosen].sum() + b_gold[chosen].sum())
        differences.append(f1_a - f1_b)

    f1_a = 2 * a_correct.sum() / (a_predicted.sum() + a_gold.sum())
    f1_b = 2 * b_correct.sum() / (b_predicted.sum() + b_gold.sum())
    low, high = np.percentile(differences, [2.5, 97.5])
    return f1_a - f1_b, low, high


# ---------------------------------------------------------------------------------------------------------
# More forgiving scores, and the kinds of mistakes
# ---------------------------------------------------------------------------------------------------------

def overlap(a, b):
    """Do two positions (start, end) share at least one token?"""
    # (2, 5) and (4, 6) share token 4 -> True. (2, 4) and (4, 6) share nothing -> False: the end is not included.
    return a[0] < b[1] and b[0] < a[1]


def kinds_of_mistakes(run, annotated):
    """Sort every predicted and every annotated mention of a run into one kind. Returns the counts."""
    counts = {"correct": 0, "boundary": 0, "false alarm": 0, "not in the sentence": 0, "missed": 0}
    for number, row in run.iterrows():
        gold_positions = annotated[number]
        for position in row["predicted"]:
            if position in gold_positions:
                counts["correct"] += 1                       # the same start and end as an annotated mention
            elif any(overlap(position, g) for g in gold_positions):
                counts["boundary"] += 1                      # it touches an annotated mention, but start or end differ
            else:
                counts["false alarm"] += 1                   # it touches no annotated mention at all
        counts["not in the sentence"] += len(row["not_found"])
        for g in gold_positions:
            if not any(overlap(g, position) for position in row["predicted"]):
                counts["missed"] += 1                        # no prediction even touches this annotated mention
    return counts


def token_level_f1(run, all_tags):
    """F1 counted on single tokens: is each token part of a disease mention or not?"""
    tp = fp = fn = 0
    for number, row in run.iterrows():
        predicted_tokens = set()                             # the token numbers that the predicted mentions cover
        for start, end in row["predicted"]:
            predicted_tokens.update(range(start, end))
        for position, tag in enumerate(all_tags[number]):
            gold_is_disease = tag != "O"
            pred_is_disease = position in predicted_tokens
            if gold_is_disease and pred_is_disease:
                tp += 1
            if pred_is_disease and not gold_is_disease:
                fp += 1
            if gold_is_disease and not pred_is_disease:
                fn += 1
    return 2 * tp / (2 * tp + fp + fn)


def overlap_level_f1(run, annotated):
    """F1 that forgives boundaries: a mention counts as found when one of the other side overlaps it."""
    predicted_hits = predicted_all = gold_hits = gold_all = 0
    for number, row in run.iterrows():
        gold_positions = annotated[number]
        predicted_all += len(row["predicted"]) + len(row["not_found"])
        predicted_hits += sum(1 for p in row["predicted"] if any(overlap(p, g) for g in gold_positions))
        gold_all += len(gold_positions)
        gold_hits += sum(1 for g in gold_positions if any(overlap(g, p) for p in row["predicted"]))
    precision = predicted_hits / predicted_all
    recall = gold_hits / gold_all
    return 2 * precision * recall / (precision + recall)


def missed_and_added(run, annotated, all_tokens):
    """Which mention texts does a run miss outright, and which does it add? Returns two counters."""
    missed, added = Counter(), Counter()
    for number, row in run.iterrows():
        tokens = all_tokens[number]
        for g in annotated[number]:                          # annotated mentions that no prediction overlaps
            if not any(overlap(g, position) for position in row["predicted"]):
                missed[" ".join(tokens[g[0]:g[1]])] += 1
        for position in row["predicted"]:                    # predictions that overlap no annotated mention
            if not any(overlap(position, g) for g in annotated[number]):
                added[" ".join(tokens[position[0]:position[1]])] += 1
    return missed, added


def table_line(run, annotated, all_tags):
    """All numbers of one run, as one line for a table of results (rounded as in the tables in results/)."""
    correct, predicted, gold = count_run(run, annotated)
    precision, recall, f1 = strict_scores(correct, predicted, gold)
    low, high = bootstrap_interval(correct, predicted, gold)
    kinds = kinds_of_mistakes(run, annotated)
    return {"precision": round(precision, 3), "recall": round(recall, 3), "F1": round(f1, 3),
            "F1 low": round(low, 3), "F1 high": round(high, 3),
            "token F1": round(token_level_f1(run, all_tags), 3),
            "overlap F1": round(overlap_level_f1(run, annotated), 3),
            "boundary": kinds["boundary"], "false alarm": kinds["false alarm"], "missed": kinds["missed"],
            "not in sentence": kinds["not in the sentence"],
            "unreadable": int((~run["readable"]).sum()),
            "seconds a sentence": round(run["seconds"].mean(), 2)}
