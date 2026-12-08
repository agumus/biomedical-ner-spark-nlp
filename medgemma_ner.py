"""Disease mentions from MedGemma 2, sentence by sentence, through a local Ollama server.

The sentences are those of the NCBI Disease corpus files that notebook 01 downloads
(data/ncbi_disease/*.tsv). For every sentence the model returns a JSON list of the
disease mentions as they are written. Nothing is scored here: the answers are stored,
one JSON line per sentence, and notebook 02 scores them with the same strict
rule as the trained systems.

Examples:
    python medgemma_ner.py --shots 0  --think off
    python medgemma_ner.py --shots 10 --think on
    python medgemma_ner.py --model medgemma2:26b-mlx-bf16 --shots 10 --think on --sample 200

A run can be stopped and started again: sentences that are already answered are skipped.
Each run has a record file (.meta.json) that says which Ollama version, which model and which
settings made its answers. A finished run is never changed. A stopped run goes on only with the
same version, model and settings, so that one run never mixes two of them.
"""
import argparse                 # reads the options of the command line (--shots, --think, ...)
import json                     # JSON: the text format of the requests, the replies and the answer files
import random                   # random choices with a fixed seed
import time
import urllib.request           # HTTP requests to the Ollama server
from pathlib import Path

# Folders, seen from the folder in which the script is started (the repository folder).
DATA = Path("data")
CORPUS = DATA / "ncbi_disease"  # the corpus files that notebook 01 downloads
OUT = DATA / "medgemma"         # the answers and the record files of the runs

# The task description. It goes into every request as the "system" message, before the sentence.
SYSTEM = """You mark disease mentions in sentences from biomedical research abstracts.

A disease mention is a stretch of the sentence that names one of these:
- a specific disease, for example "diastrophic dysplasia";
- a class of diseases, for example "autosomal recessive disease";
- several diseases named together, for example "colorectal, endometrial and ovarian cancers";
- a disease name used as a modifier of another word, for example "C7-deficient" in "C7-deficient cases".
An abbreviation of a disease is a mention too. Mark a mention every time it appears.

Return the mentions exactly as they are written in the sentence, in the order in which they appear.
If the sentence names no disease, return an empty list."""

# The shape of the answer we want, as a JSON schema: an object with one field, "mentions", which is
# a list of strings. Ollama forces the model's answer into this shape.
ANSWER_FORMAT = {
    "type": "object",
    "properties": {"mentions": {"type": "array", "items": {"type": "string"}}},
    "required": ["mentions"],
}


def read_sentences(path):
    """A corpus file -> list of sentences; a sentence is a list of (token, tag)."""
    # In the file every line is "token<tab>tag", and an empty line ends a sentence.
    sentences, current = [], []                 # current = the sentence that is being collected
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if not line.strip():                    # an empty line: the sentence is over
            if current:
                sentences.append(current)
                current = []
            continue
        token, tag = line.split("\t")
        current.append((token, tag))
    if current:                                 # the last sentence, if the file does not end with an empty line
        sentences.append(current)
    return sentences


def annotated_mentions(sentence):
    """The annotated mentions of a sentence, as strings, in order."""
    # The same walk through the tags as scoring.spans, but it returns the text
    # of each mention and not its position. start = where the open mention began; None = no mention is open.
    mentions, start = [], None
    tags = [tag for _, tag in sentence] + ["O"]         # the extra "O" closes a mention at the very end
    for i, tag in enumerate(tags):
        if start is not None and not tag.startswith("I-"):      # the open mention ends here
            mentions.append(" ".join(token for token, _ in sentence[start:i]))
            start = None
        if tag.startswith("B-"):                                # a new mention begins here
            start = i
    return mentions


def text_of(sentence):
    """A sentence -> its tokens joined with spaces. This is the text the model gets."""
    return " ".join(token for token, _ in sentence)


def read_answer(raw):
    """The model's answer as text -> (the list of mentions, whatever text follows the JSON object).

    The first JSON object of the answer is taken. Now and then the model writes a stray character
    after it, for example a second closing brace. That rest is not used, but it is kept and counted.
    """
    text = raw.strip()
    # raw_decode reads the first JSON object of the text and says at which character it ends.
    # If the text does not begin with a JSON object, it raises an error (the caller handles that).
    answer, end = json.JSONDecoder().raw_decode(text)
    # The mentions as strings, and whatever text follows the object.
    return [str(mention) for mention in answer["mentions"]], text[end:].strip()


def call(host, body, timeout=900):
    """Send one request to the model and return the reply as a dictionary."""
    # The body travels as JSON text; the header tells the server so. We wait up to 900 seconds for the reply.
    request = urllib.request.Request(host + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def get(host, path):
    """Ask the server something that needs no input, for example its version or its list of models."""
    with urllib.request.urlopen(host + path, timeout=30) as response:
        return json.load(response)


def main():
    # 1. The options of the command line. Each one has a default, so "python medgemma_ner.py" alone works.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="medgemma2:26b")
    parser.add_argument("--split", default="test", choices=["test", "devel"])
    parser.add_argument("--shots", type=int, default=0, help="labelled sentences from the training file shown as examples")
    parser.add_argument("--think", default="off", choices=["on", "off"])
    parser.add_argument("--sample", type=int, default=0, help="use a fixed random sample of this many sentences (0 = all)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--host", default="http://localhost:11434")
    args = parser.parse_args()

    # 2. The sentences to work on: the whole file, or a fixed random sample of it.
    # indices holds the numbers of these sentences. With the same seed the sample is the same in every run.
    sentences = read_sentences(CORPUS / f"{args.split}.tsv")
    indices = list(range(len(sentences)))
    if args.sample:
        indices = sorted(random.Random(args.seed).sample(indices, args.sample))

    # 3. The examples: a fixed random draw from the training file, shown as earlier turns of the conversation.
    # Each example is two messages: the sentence as "user", and the right answer in our JSON format as "assistant".
    example_ids, examples = [], []
    if args.shots:
        train = read_sentences(CORPUS / "train.tsv")
        example_ids = sorted(random.Random(args.seed).sample(range(len(train)), args.shots))
        for i in example_ids:
            examples.append({"role": "user", "content": "Sentence: " + text_of(train[i])})
            examples.append({"role": "assistant", "content": json.dumps({"mentions": annotated_mentions(train[i])})})

    # 4. The two files of this run. The settings are part of the name, so every setting has files of its own:
    # <name>.jsonl holds the answers, one JSON object per line; <name>.meta.json is the record of the run.
    name = f"{args.model.replace(':', '_')}__shots{args.shots}__think-{args.think}__{args.split}"
    if args.sample:
        name += f"__sample{args.sample}"
    OUT.mkdir(parents=True, exist_ok=True)
    out_file, meta_file = OUT / f"{name}.jsonl", OUT / f"{name}.meta.json"

    # 5. What is answered already? The run may have been stopped before. done = the numbers of those sentences.
    done = set()
    if out_file.exists():
        done = {json.loads(line)["i"] for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    # The record of the run so far: which Ollama, which model and which settings made the answers in the file.
    on_record = json.loads(meta_file.read_text(encoding="utf-8")) if done and meta_file.exists() else None

    # Options that make the model repeatable: always the most likely next token (temperature 0), a fixed seed
    # for whatever randomness remains, and an upper limit for the length of the output in tokens.
    options = {"temperature": 0, "seed": args.seed, "num_predict": 4096}
    # settings = everything this start would do. differs = the settings that are not as in the record so far.
    settings = {"model": args.model, "split": args.split, "sentences": len(indices), "sample": args.sample,
                "shots": args.shots, "example_sentences_of_training_file": example_ids,
                "think": args.think, "options": options, "system_prompt": SYSTEM}
    differs = [key for key, value in settings.items() if on_record and on_record.get(key) != value]

    # A finished run is left exactly as it is: its record must keep saying what made its answers,
    # also when another Ollama version is installed by now. The server is not even asked.
    if all(i in done for i in indices):
        made = (f"made with Ollama {on_record.get('ollama_version')}, {on_record.get('started')} to "
                f"{on_record.get('finished')}" if on_record else "its record file is missing")
        print(f"{name}: complete, {len(done)} answers ({made}). Nothing to do, nothing was changed.")
        if differs:
            print(f"  Note: this command differs from the run on record in: {', '.join(differs)}.")
        return

    # 6. Ask the server which version it is, and which exact build of the model it has (the digest is a
    # fingerprint of the model's files).
    models = {m["name"]: m for m in get(args.host, "/api/tags")["models"]}
    server = {"model_digest": models.get(args.model, {}).get("digest"),
              "ollama_version": get(args.host, "/api/version")["version"]}
    differs += [key for key, value in server.items() if on_record and on_record.get(key) != value]

    # A run that was stopped goes on only with what made its first answers: one run, one version.
    if differs:
        now_in_use = {**settings, **server}
        lines = [f"  {key}: on record {repr(on_record.get(key))[:70]}, now {repr(now_in_use[key])[:70]}" for key in differs]
        raise SystemExit(f"{name}: {len(done)} answers exist, and this start differs from the run on record:\n"
                         + "\n".join(lines) + "\nOne run must not mix two versions or settings. Nothing was changed.\n"
                         "Either go on with what made the first answers (for another Ollama server: --host), or move\n"
                         f"{out_file} and {meta_file} away and start the run again.")

    # 7. Write the record file before the first request, so that it exists also when the run is stopped.
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    meta = {"model": args.model, **server,
            **{key: value for key, value in settings.items() if key != "model"}, "started": now}
    if on_record:      # the run goes on: its first start stays, this start is added
        meta["started"] = on_record.get("started")
        meta["resumed"] = on_record.get("resumed", []) + [now]
    elif done:         # answers without a record file: the new record says so
        meta["answers_before_this_record"] = len(done)
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{name}: {len(indices)} sentences, {len(done)} already answered")

    # 8. The loop: one request per sentence, and one line in the answers file per reply.
    # The file is opened with "a" (append): new lines are added behind those that are there already.
    start, answered = time.time(), 0
    with open(out_file, "a", encoding="utf-8") as out:
        for i in indices:
            if i in done:                               # answered in an earlier start: skip
                continue
            sentence = text_of(sentences[i])
            # The request: the task, the examples (*examples unpacks the list into single messages), the sentence.
            body = {"model": args.model, "stream": False, "format": ANSWER_FORMAT, "think": args.think == "on",
                    "options": options,
                    "messages": [{"role": "system", "content": SYSTEM}, *examples,
                                 {"role": "user", "content": "Sentence: " + sentence}]}
            # What is stored for this sentence. mentions stays None when the answer cannot be read.
            record = {"i": i, "sentence": sentence, "mentions": None, "rest": "", "error": None}
            t0 = time.time()
            try:
                answer = call(args.host, body)
                record["raw"] = answer["message"]["content"]
                record["output_tokens"] = answer.get("eval_count")
                record["mentions"], record["rest"] = read_answer(record["raw"])
            except Exception as error:  # a failed or unreadable answer is stored, not hidden
                record["error"] = f"{type(error).__name__}: {error}"[:300]
            record["seconds"] = round(time.time() - t0, 2)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()                                 # write to the disk now, so that a stop loses nothing
            answered += 1
            if answered % 50 == 0:                      # a progress line after every 50 sentences
                per_sentence = (time.time() - start) / answered
                left = (len(indices) - len(done) - answered) * per_sentence / 60
                print(f"  {len(done) + answered}/{len(indices)}  {per_sentence:.1f} s a sentence, about {left:.0f} min left", flush=True)

    # 9. All sentences are answered: the end time goes into the record file.
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{name}: finished, {answered} new answers in {(time.time() - start) / 60:.1f} min -> {out_file}")


# This part runs only when the file is started as a script, not when a notebook imports from it.
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:      # Ctrl+C: the answers so far are in the file
        print("\nStopped. Start the same command again to continue; finished sentences are skipped.")
        raise SystemExit(130)
