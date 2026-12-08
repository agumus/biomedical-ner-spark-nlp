"""Is the model that is fine-tuned in notebook 03 the BioBERT that gave the vectors of notebook 01?

Spark NLP's page for biobert_pubmed_base_cased says that it was imported from the BioBERT authors' repository
and does not name the version. So the two are compared by numbers: the vectors that notebook 01 stored
for the development file (data/embedded/biobert_pubmed_base_cased/devel) against the output of
dmis-lab/biobert-base-cased-v1.1 at the first word piece of every token.

Two steps, because no environment has both Spark and PyTorch. From the repository folder:
    (environment sparknlp)  python check_same_biobert.py extract <folder for the intermediate file>
    (environment hfner)     python check_same_biobert.py compare <the same folder>

Result on 7 Dec 2026: 1,116 tokens of 40 sentences; cosine with the first piece's vector 0.999997 on average
and 0.999976 at the lowest (with the last piece's vector 0.94, with the mean of the pieces 0.98).
So the weights are the same, and Spark NLP hands back the vector of a token's first word piece.
"""
import json
import os
import sys
from pathlib import Path

step = sys.argv[1]
SCRATCH = Path(sys.argv[2]).resolve()
SAMPLE = SCRATCH / "sparknlp_biobert_vectors_devel_40.json"
SENTENCES = 40

if step == "extract":
    java_folder = Path(sys.prefix) / "lib" / "jvm"
    if "JAVA_HOME" not in os.environ and java_folder.exists():
        os.environ["JAVA_HOME"] = str(java_folder)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    import platform
    import sparknlp
    import pyspark.sql.functions as F

    spark = sparknlp.start(apple_silicon=platform.system() == "Darwin" and platform.machine() == "arm64",
                           params={"spark.driver.host": "127.0.0.1", "spark.driver.bindAddress": "127.0.0.1"})
    spark.sparkContext.setLogLevel("ERROR")
    table = spark.read.parquet("data/embedded/biobert_pubmed_base_cased/devel")
    rows = table.select(F.col("token.result").alias("tokens"),
                        F.col("embeddings.embeddings").alias("vectors")).limit(SENTENCES).collect()
    sample = [{"tokens": list(row["tokens"]), "vectors": [list(map(float, vector)) for vector in row["vectors"]]}
              for row in rows]
    SAMPLE.write_text(json.dumps(sample))
    print(f"{len(sample)} sentences with their stored vectors written to {SAMPLE.name}")
    spark.stop()

elif step == "compare":
    import statistics
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))     # the repository folder, for finetune_ner
    import finetune_ner as ft
    from transformers import BertModel

    tokenizer = ft.load_tokenizer()
    model = BertModel.from_pretrained(ft.model_folder(), add_pooling_layer=False).eval()
    cosine = torch.nn.functional.cosine_similarity
    first, last, mean = [], [], []
    with torch.no_grad():
        for row in json.loads(SAMPLE.read_text()):
            encoded = tokenizer([row["tokens"]], is_split_into_words=True, return_tensors="pt")
            hidden = model(**encoded).last_hidden_state[0]           # [pieces, 768]
            token_of_piece = encoded.word_ids(0)
            stored = torch.tensor(row["vectors"])                    # [tokens, 768], from Spark NLP
            for number in range(len(row["tokens"])):
                pieces = [place for place, token in enumerate(token_of_piece) if token == number]
                first.append(cosine(hidden[pieces[0]], stored[number], dim=0).item())
                last.append(cosine(hidden[pieces[-1]], stored[number], dim=0).item())
                mean.append(cosine(hidden[pieces].mean(0), stored[number], dim=0).item())
    print(f"tokens compared: {len(first)}")
    print(f"cosine with the vector of the first piece: mean {statistics.mean(first):.6f}, lowest {min(first):.6f}")
    print(f"cosine with the vector of the last piece : mean {statistics.mean(last):.6f}")
    print(f"cosine with the mean of the pieces       : mean {statistics.mean(mean):.6f}")
else:
    raise SystemExit("the first argument is extract or compare")
