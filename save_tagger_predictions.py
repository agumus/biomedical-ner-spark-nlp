"""Keep the predictions of the two trained Spark NLP taggers in plain files.

Why: the fine-tuning (notebook 03) runs in an environment without Spark. To compare its model with the
two taggers sentence by sentence, the taggers' predictions must be there as files that need no Spark.

What it does: it loads the two taggers trained in notebook 01 (models/), lets each of them tag
the development file and the test file (data/embedded/ holds both files with their vectors), and writes the
predicted tags of every sentence, in the order of the corpus file, into results/predictions/.
Nothing is trained, and models/ and data/ are only read.

Run it with the environment "sparknlp", from the repository folder:
    python save_tagger_predictions.py

Two safeguards:
- The strict F1 computed from the tags must equal the value on record
  (results/scores_*.json). If not, nothing is written.
- A file that exists is never overwritten. If the predictions on the disk differ from the new ones,
  the script stops and says so.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

# Tell Spark where Java is, and which Python its helper processes should use (as in the notebooks).
java_folder = Path(sys.prefix) / "lib" / "jvm"
if "JAVA_HOME" not in os.environ and java_folder.exists():
    os.environ["JAVA_HOME"] = str(java_folder)
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

import sparknlp
import pyspark.sql.functions as F
from sparknlp.annotator import NerDLModel

import scoring

OUT = Path("results") / "predictions"
RESULTS = Path("results")

# key of the tagger -> (how it is called in the tables, the folder of the trained model, the folder of its vectors)
TAGGERS = {"glove_100d": ("Spark NLP tagger on GloVe vectors", "models/ner_glove_100d", "data/embedded/glove_100d"),
           "biobert_pubmed_base_cased": ("Spark NLP tagger on BioBERT vectors", "models/ner_biobert_pubmed_base_cased",
                                         "data/embedded/biobert_pubmed_base_cased")}


def known_f1():
    """The strict F1 values on record: (tagger, file) -> F1."""
    glove = json.loads((RESULTS / "scores_glove_100d.json").read_text())                    # the GloVe tagger
    biobert = json.loads((RESULTS / "scores_biobert_pubmed_base_cased.json").read_text())   # the BioBERT tagger
    return {("glove_100d", "test"): glove["entity_f1"],
            ("biobert_pubmed_base_cased", "test"): biobert["entity_f1"],
            ("glove_100d", "devel"): biobert["development_f1_glove"],
            ("biobert_pubmed_base_cased", "devel"): biobert["development_f1_biobert"]}


def predict(model, table):
    """Let a model tag every sentence of a Spark table. Returns a pandas table, one row per sentence."""
    tagged = model.transform(table)                 # adds the column "ner"
    three_lists = tagged.select(F.col("token.result").alias("tokens"),
                                F.col("label.result").alias("gold"),      # the annotated tags
                                F.col("ner.result").alias("pred"))        # the predicted tags
    frame = three_lists.toPandas()
    for column in ["tokens", "gold", "pred"]:
        frame[column] = frame[column].map(list)
    return frame


def main():
    # Java's start-up messages go into a log file and not onto the screen.
    Path("logs").mkdir(exist_ok=True)
    java_messages = open(Path("logs") / "java_messages_save_predictions.log", "w")
    on_mac_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
    on_linux_arm = platform.system() == "Linux" and platform.machine() in ("aarch64", "arm64")
    normal_place = os.dup(2)
    os.dup2(java_messages.fileno(), 2)
    spark = sparknlp.start(apple_silicon=on_mac_arm, aarch64=on_linux_arm,
                           params={"spark.driver.host": "127.0.0.1", "spark.driver.bindAddress": "127.0.0.1"})
    os.dup2(normal_place, 2)
    os.close(normal_place)
    spark.sparkContext.setLogLevel("ERROR")
    print("Spark", spark.version, "| Spark NLP", sparknlp.version())

    known = known_f1()
    OUT.mkdir(parents=True, exist_ok=True)
    for key, (system, model_folder, vectors_folder) in TAGGERS.items():
        model = NerDLModel.load(model_folder)                        # the trained tagger
        # The time at which the model folder was written tells the training run apart (as in results/runs.csv).
        trained_at = time.strftime("%Y-%m-%d %H:%M", time.localtime(Path(model_folder).stat().st_mtime))
        for file in ["devel", "test"]:
            all_tokens, all_tags, annotated = scoring.read_corpus(f"data/ncbi_disease/{file}.tsv")
            frame = predict(model, spark.read.parquet(f"{vectors_folder}/{file}"))
            # The predicted tags in the order of the corpus file (Spark does not promise that order).
            predicted_tags = scoring.tagger_tags(frame, all_tokens, all_tags)
            assert [len(tags) for tags in predicted_tags] == [len(tokens) for tokens in all_tokens], "a tag per token"

            # Check 1: the run made from the tags equals the run that the notebooks made from the Spark table.
            run = scoring.tags_run(predicted_tags)
            assert list(run["predicted"]) == list(scoring.tagger_run(frame, all_tokens, all_tags)["predicted"])
            # Check 2: its strict F1 is the recorded one.
            correct, predicted, gold = scoring.count_run(run, annotated)
            precision, recall, f1 = scoring.strict_scores(correct, predicted, gold)
            if abs(f1 - known[(key, file)]) > 1e-9:
                raise SystemExit(f"{key}, {file}: strict F1 {f1:.6f}, but {known[(key, file)]:.6f} is on record. Nothing written.")

            # One line of text per sentence: its tags, separated by spaces.
            record = {"system": system, "model": key, "model_folder": model_folder, "trained_at": trained_at,
                      "file": file, "sentences": len(predicted_tags),
                      "mentions_predicted": int(predicted.sum()), "mentions_correct": int(correct.sum()),
                      "mentions_annotated": int(gold.sum()), "strict_f1": float(f1),
                      "spark_nlp": sparknlp.version(),
                      "tags": [" ".join(tags) for tags in predicted_tags]}
            target = OUT / f"{key}__{file}.json"
            if target.exists():
                on_disk = json.loads(target.read_text(encoding="utf-8"))
                if on_disk["tags"] != record["tags"]:
                    raise SystemExit(f"{target}: the predictions on the disk differ from the new ones. Nothing was changed.")
                print(f"{target.name}: on the disk already, and equal. Not written again. Strict F1 {f1:.4f}")
                continue
            target.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"{target.name}: {len(predicted_tags)} sentences, predicted {predicted.sum()}, correct {correct.sum()}, "
                  f"annotated {gold.sum()}, strict F1 {f1:.4f} (as recorded)")
    spark.stop()


if __name__ == "__main__":
    main()
