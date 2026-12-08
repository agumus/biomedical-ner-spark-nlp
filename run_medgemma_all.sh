#!/bin/zsh
# All MedGemma 2 runs of the comparison, one after the other. About three to four hours on an M5 Max.
# Start it from the repository folder, after notebook 01 has downloaded the corpus:
#     caffeinate -i ./run_medgemma_all.sh        (caffeinate keeps the Mac awake)
# It can be stopped and started again: finished sentences are skipped.
# A finished run is never changed, and a stopped run goes on only with the same Ollama version, model
# and settings (see medgemma_ner.py). The runs of 6 Dec 2026 were made with Ollama 0.40.17. Their answers
# and record files are in data/medgemma/ and belong to this repository; starting this script again
# prints "complete" for each of them and changes nothing.
#
# Fixed on 6 Dec 2026, before any of these runs: all four settings are reported. Where a single
# number has to stand for MedGemma 2, it is the setting with ten examples and thinking on.
# A mention counts as found only if its words stand in the sentence exactly as the model wrote them.
# The first JSON object of an answer is taken; a stray character after it is ignored and counted.
# An answer that cannot be read at all counts as "no mention"; nothing is asked twice; the number is reported.
set -e

# The whole test file, 4-bit build. The two quick runs first, then the setting that carries the
# headline number (ten examples, thinking on), and the longest run last.
python3 medgemma_ner.py --shots 0  --think off
python3 medgemma_ner.py --shots 10 --think off
python3 medgemma_ner.py --shots 10 --think on
python3 medgemma_ner.py --shots 0  --think on

# A fixed sample of 200 test sentences, full-precision build: what does the 4-bit build cost?
python3 medgemma_ner.py --model medgemma2:26b-mlx-bf16 --sample 200 --shots 0  --think off
python3 medgemma_ner.py --model medgemma2:26b-mlx-bf16 --sample 200 --shots 10 --think off
python3 medgemma_ner.py --model medgemma2:26b-mlx-bf16 --sample 200 --shots 10 --think on
python3 medgemma_ner.py --model medgemma2:26b-mlx-bf16 --sample 200 --shots 0  --think on
