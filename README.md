# Disease mentions in biomedical text: a Spark NLP tagger, a fine-tuned BioBERT and MedGemma 2 on one test set

Three ways to find disease mentions, scored on the same 940 test sentences of the NCBI Disease corpus with the same strict rule:

1. a tagger trained with the open-source [Spark NLP](https://github.com/JohnSnowLabs/spark-nlp) library, once on GloVe vectors and once on BioBERT vectors;
2. BioBERT fine-tuned with Hugging Face Transformers in a plain PyTorch loop;
3. MedGemma 2, an open medical LLM, which is asked and not trained.

The tagger on GloVe vectors is also packaged as a Spark NLP pipeline that reads plain text and runs from the command line or in a Docker container without a network.

Everything ran on one laptop (Apple M5 Max, 128 GB). The rules for every run on the test file were written down before the run, and every run is reported.

## Results

Strict entity-level scores on the standard test file (940 sentences, 960 annotated mentions). A predicted mention counts only if its first and its last token equal an annotated mention. The interval is a 95% bootstrap interval over sentences.

| System | Precision | Recall | F1 | 95% interval of the F1 |
| --- | --- | --- | --- | --- |
| Spark NLP tagger on GloVe vectors, training run 1 | 0.840 | 0.820 | 0.830 | 0.804 to 0.855 |
| Spark NLP tagger on GloVe vectors, training run 2 | 0.831 | 0.818 | 0.824 | 0.800 to 0.849 |
| Spark NLP tagger on BioBERT vectors | 0.880 | 0.844 | 0.862 | 0.843 to 0.882 |
| BioBERT fine-tuned, the seed fixed in advance | 0.871 | 0.872 | 0.871 | 0.853 to 0.890 |
| MedGemma 2, no examples, thinking off | 0.715 | 0.727 | 0.721 | 0.693 to 0.748 |
| MedGemma 2, no examples, thinking on | 0.790 | 0.775 | 0.782 | 0.755 to 0.809 |
| MedGemma 2, ten examples, thinking off | 0.784 | 0.745 | 0.764 | 0.739 to 0.789 |
| MedGemma 2, ten examples, thinking on (the setting fixed in advance) | 0.792 | 0.746 | 0.768 | 0.741 to 0.794 |

**Five fine-tuning runs with different seeds:** 0.871, 0.881, 0.892, 0.886 and 0.892. Mean 0.885, standard deviation 0.009. The seed that was fixed in advance for the table, 7, turned out to be the lowest of the five. It stays in the table; the mean and the range stand next to it.

### Differences on the same sentences

Paired bootstrap, 95% intervals. A difference counts as real here only if its interval excludes zero.

| Comparison | Difference in F1 | 95% interval |
| --- | --- | --- |
| Tagger on BioBERT vectors minus tagger on GloVe vectors | +0.038 | +0.019 to +0.057 |
| Fine-tuned BioBERT minus tagger on GloVe vectors | +0.047 | +0.024 to +0.070 |
| Fine-tuned BioBERT minus tagger on BioBERT vectors | +0.010 | -0.010 to +0.030 |
| Tagger on GloVe vectors minus MedGemma 2 (four settings) | +0.042 to +0.103 | all exclude zero |
| Tagger on BioBERT vectors minus MedGemma 2 (four settings) | +0.079 to +0.141 | all exclude zero |
| Fine-tuned BioBERT minus MedGemma 2 (four settings) | +0.089 to +0.150 | all exclude zero |

The fine-tuned model in these lines is the run with the seed fixed in advance. For that run the lead over the tagger on BioBERT vectors is inside the noise of the test file. The other four runs are ahead of that tagger by 0.020 to 0.030, each with an interval that excludes zero.

### What the numbers say

- **Better vectors help the same tagger.** With BioBERT vectors in place of GloVe, the Spark NLP tagger makes fewer boundary mistakes (102, then 73) and fewer false alarms (58, then 37).
- **Fine-tuning helps on new disease names.** Of the 960 test mentions, 591 have a text that is also a mention in the training file, and 369 do not. All trained systems find 92 to 95% of the first group. Of the new names the tagger finds 61% on GloVe vectors and 68% on BioBERT vectors, and the fine-tuned model 80%.
- **The model that is only asked misses mentions.** MedGemma 2 got a short task description and at most ten examples. In the setting fixed in advance it misses 151 mentions outright, against 67 to 83 for the trained systems. Its gap is not about boundaries.
- **The 4-bit build of MedGemma 2 shows no loss.** On a fixed sample of 200 test sentences the full-precision build scored 0.727, 0.774, 0.759 and 0.775 in the four settings, the 4-bit build 0.722, 0.810, 0.781 and 0.771.
- **Some mistakes are the corpus's conventions.** `APC` and `DMD` stay false alarms for every trained system: the corpus marks them as a disease in one sentence and leaves them unmarked as a gene in the next.

Kinds of mistakes on the test file:

| | Tagger, GloVe vectors | Tagger, BioBERT vectors | Fine-tuned BioBERT | MedGemma 2 (setting fixed in advance) |
| --- | --- | --- | --- | --- |
| Correct | 785 | 810 | 837 | 716 |
| Boundary (overlaps a mention, but start or end differ) | 102 | 73 | 66 | 104 |
| False alarm | 58 | 37 | 58 | 83 |
| Missed outright | 80 | 83 | 67 | 151 |

This is not a ranking of a trained model against an LLM. The trained systems learned the corpus's annotation rules from 5,432 sentences. MedGemma 2 saw none or ten.

## The pipeline on plain text

The tagger reads sentences that the corpus has already cut into tokens. For plain text, the packaged pipeline has six stages: document, sentences, tokens, GloVe vectors, the tagger, and `NerConverter`, which joins the tags into mentions with their character offsets. It uses the tagger on GloVe vectors, chosen by the rule below.

- **The tokenizer must cut as the corpus does.** In the corpus a token is a run of letters and digits, or a single other character. Spark NLP's standard `Tokenizer` keeps words such as *non-insulin-dependent* in one piece. On the 923 development sentences written out as plain text, a `RegexTokenizer` with the corpus's pattern gives the corpus's tokens in all 923 and a strict F1 of 0.842, as the tagger has on the corpus's own tokens; the standard tokenizer gives them in 455 and an F1 of 0.812.
- **From the command line:** `python run_ner.py examples/sample_note.txt` prints every mention with its first and last character in the text.
- **In Docker, without a network.** The image (about 3.5 GB) holds Java 11, Python 3.11, Spark NLP and the saved pipeline. Spark NLP's Java libraries are downloaded while the image is built, so a run needs no network:

  ```bash
  docker build -t disease-ner .                     # after notebook 04 has saved models/pipeline_glove_100d
  docker run --rm --network none disease-ner        # the sample note in the image
  docker run --rm --network none -v "$PWD/my_note.txt:/app/note.txt" disease-ner note.txt
  ```

  With Colima on a Mac, a file to be mounted must lie in the home folder.
- **50 clinical sample notes, as a demonstration.** The pipeline was run on the 50 notes of `mt_samples.csv` from John Snow Labs' public spark-nlp-workshop repository, all from hematology and oncology (consultations, follow-up visits, operative and procedure notes, two discharge summaries): 2,415 sentences, 37,128 tokens, 1,288 mentions found ([results/clinical_notes_mentions.csv](results/clinical_notes_mentions.csv)). The notes carry no annotation and the output was not evaluated, so nothing is claimed about how many of these mentions are right. The output shows where a tagger trained on research abstracts meets clinical text: headings in capitals such as *PRINCIPAL DIAGNOSIS* are marked, symptoms such as *shortness of breath* are marked, and a finding that a note denies is marked like any other, because the pipeline has no step that tells a present finding from an absent one.

## What was fixed before the runs

Each rule was written down before the run it governs, with one exception that point 3 names. Where a rule went against the result, the rule was kept and both numbers are reported.

1. **The Spark NLP tagger:** `NerDLApproach`, 20 epochs, learning rate 0.003, batch size 16, seed 7, the model after the last epoch. Every training run is listed in [results/runs.csv](results/runs.csv); none is picked.
2. **BioBERT vectors:** the same settings; only the vectors change. Which tagger is packaged was decided on the development file. There the two were tied (0.842 and 0.845; difference +0.003, interval -0.017 to +0.023), so the smaller tagger on GloVe vectors stayed, although the other one is ahead on the test file.
3. **MedGemma 2:** all four settings are reported. The number that stands for it is the setting with ten examples and thinking on (0.768), fixed beforehand, although another setting scored 0.782. A mention counts only if its words stand in the sentence as the model wrote them; an answer that cannot be read counts as no mention; nothing is asked twice. One rule was refined after the runs and before any answer was scored: where a mention is placed in its sentence. The rule written down first counted every place where its words stand; the rule used places the mentions in the order of the answer, one place each. Both are reported; they differ by 0.001 to 0.004 in F1.
4. **Fine-tuning:** `dmis-lab/biobert-base-cased-v1.1` at a pinned revision, standard settings without any search (AdamW, learning rate 3e-5, weight decay 0.01, warm-up over 10% of the updates, batch size 16, 10 epochs, gradient clipping at 1.0). The epoch is chosen on the development file. The test file is tagged once per run. Five seeds, all reported, seed 7 for the table.

## Checks that caught something

- **A silent cut.** Spark NLP's BERT annotator reads 128 word pieces of a sentence unless told otherwise. The longest training sentence (123 tokens) came back with 88 vectors and no error. The limit is set to 512, and notebook 01 checks that every token has a vector.
- **A cased model fed lower-case text.** The BioBERT repository on the Hugging Face Hub has no tokenizer settings, and the library then lower-cases the input without a warning (`APC` became `a ##p ##c`). The code sets the option and checks it.
- **An option that needs its metric named.** With `setUseBestModel(True)` alone, a trial run returned the model after the last epoch, although an earlier epoch had the higher F1 on the development file. The option picks the best model by a metric that is set separately (`setBestModelMetric`), and the trial had not set it. The runs here do not use the option: the model after the last epoch was fixed in advance, and notebook 01 checks which epoch the loaded model is.
- **A tokenizer that does not cut like the corpus.** On plain text it would have cost three points of F1 (see the pipeline above).
- **Two counts of the same score.** The strict scores of the taggers and of the fine-tuned model are computed by the project's own code and by `seqeval` in strict mode; the notebooks stop if the two differ. In the strict count a mention begins only at a `B-` tag. `seqeval`'s default mode, the older CoNLL way of counting, also begins one at an `I-` tag that follows an `O`. That changes nothing for the two taggers, and it gives the five fine-tuned runs 0.862 to 0.891 (mean 0.879) in place of 0.871 to 0.892 (mean 0.885); notebook 03 shows both counts for the run in the table.
- **The same weights.** The fine-tuned model starts from the weights behind Spark NLP's `biobert_pubmed_base_cased`: for 1,116 tokens of the development file the stored Spark NLP vectors equal the Hub model's output at each token's first word piece (cosine 0.99997 or higher; `check_same_biobert.py`). So the two BioBERT rows of the table start from the same model and differ only in how it is used.
- **The record, checked on every run.** Each notebook first shows that it works with the models and predictions behind the reported numbers, then checks every number it prints against `results/`.

## What is in the repository

| File | What it is |
| --- | --- |
| `01_spark_nlp_tagger.ipynb` | the corpus, the vectors, both Spark NLP taggers, their scores, the rule that chose the packaged tagger, the kinds of mistakes, every training run |
| `02_medgemma2_comparison.ipynb` | how MedGemma 2 was asked, its four settings scored from the stored answers, the 4-bit check, the differences to the trained systems |
| `03_biobert_fine_tuning.ipynb` | the fine-tuning settings, word pieces, the five runs, all systems in one table |
| `04_pipeline_on_plain_text.ipynb` | the pipeline from plain text to mentions, the tokenizer check, the sample note and the 50 clinical notes |
| `scoring.py` | the scoring code used for every system |
| `finetune_ner.py`, `run_finetune_all.sh` | the fine-tuning: one training run per seed |
| `medgemma_ner.py`, `run_medgemma_all.sh` | the runs of MedGemma 2 through a local Ollama server |
| `save_tagger_predictions.py` | writes the taggers' predictions to plain files, for the environment without Spark |
| `check_same_biobert.py` | the check that both BioBERT models have the same weights |
| `run_ner.py`, `examples/sample_note.txt` | the saved pipeline on one text file, and a made-up note |
| `Dockerfile`, `docker_entrypoint.sh`, `.dockerignore` | the image that runs the pipeline without a network |
| `results/` | every score, table and prediction behind the numbers above; `results/finetune/` holds the five fine-tuning runs |
| `data/medgemma/` | the answers of MedGemma 2, with the model version and the settings of each run |

The notebooks hold the outputs of my own runs. With the saved models and result files, each runs in under a minute.

## How to repeat it

Two environments, because Spark NLP and PyTorch are kept apart.

```bash
# Spark NLP: notebooks 01, 02 and 04 (Python 3.11, Java 11)
conda env create -f environment.yml
conda activate sparknlp
python -m ipykernel install --user --name sparknlp --display-name "Python (sparknlp)"

# Fine-tuning: notebook 03 (Python 3.12)
conda create -n hfner python=3.12
conda activate hfner
pip install -r requirements-hf.txt
python -m ipykernel install --user --name hfner --display-name "Python (hfner)"
```

Run the notebooks in their order. With an empty `models/`, notebook 01 downloads the corpus and trains both taggers (about 25 minutes on an Apple M5 Max), and notebook 04 builds and saves the pipeline that `run_ner.py` and the Docker image use. Notebook 03 reads the five finished runs in `results/finetune/`; to train them again, move those five files away first, and the same Run All trains five runs (about 80 minutes on an Apple M5 Max). The MedGemma 2 runs need a local [Ollama](https://ollama.com) server with the models `medgemma2:26b` and `medgemma2:26b-mlx-bf16` and take three to four hours (`./run_medgemma_all.sh`); their answers are in `data/medgemma/`, so notebook 02 runs without them.

Training is not exactly repeatable, neither in Spark NLP nor on a GPU with PyTorch: a second run with the same seed gives slightly different numbers. That is why every run is listed and several seeds are reported. With newly trained models, the notebooks show the new numbers and leave the record in `results/` as it is.

## Data and models

- **NCBI Disease corpus** (Doğan, Leaman and Lu, 2014), in the CoNLL files of [spyysalo/ncbi-disease](https://github.com/spyysalo/ncbi-disease): 5,432 training, 923 development and 940 test sentences. A United States Government work in the public domain. Notebook 01 downloads it; the answer files of MedGemma 2 and the tables of mistakes quote its test sentences.
- **GloVe** (`glove_100d`) and **BioBERT** (`biobert_pubmed_base_cased`) from the Spark NLP models hub.
- **BioBERT** for fine-tuning: [dmis-lab/biobert-base-cased-v1.1](https://huggingface.co/dmis-lab/biobert-base-cased-v1.1). Its entry on the Hub names no licence; the authors' [repository](https://github.com/dmis-lab/biobert) carries the Apache License 2.0.
- **MedGemma 2** (`medgemma2:26b`, a 4-bit build, run with Ollama 0.40.17) is under Google's Health AI Developer Foundations terms of use. Its outputs here are research outputs and not for clinical use.
- **Clinical sample notes:** `mt_samples.csv` from John Snow Labs' public [spark-nlp-workshop](https://github.com/JohnSnowLabs/spark-nlp-workshop) repository (Apache License 2.0). Notebook 04 downloads it; the notes are not stored here, only the mentions found in them and, in the output of notebook 04, the first lines of one note.

No model weights are stored in this repository.

## Limits

- The corpus is research abstracts from PubMed, not clinical notes. The pipeline was run on clinical sample notes but not evaluated there.
- The scores measure agreement with one corpus's way of marking disease names. Some of the "mistakes" are arguable annotations.
- One entity type, one corpus, one machine. No search for better settings was made, on purpose.
- The comparison with MedGemma 2 says what an LLM does when it is asked without training on this corpus. It does not say what it could do after fine-tuning.
- The pipeline finds mentions; it does not tell a present finding from a denied one, or the patient's disease from a relative's.

## How this was made

I worked with an AI coding assistant (Claude) on the code and the notebooks. I ran every notebook and every long run myself, on my own machine. The decisions and the conclusions are mine.

## Licence

The code is under the MIT licence. The data and the models keep their own terms.
