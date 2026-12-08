"""Find the disease mentions in a text file with the saved Spark NLP pipeline.

    python run_ner.py examples/sample_note.txt
    python run_ner.py my_note.txt --pipeline models/pipeline_glove_100d

The pipeline is the one that notebook 04 builds and saves: it cuts the text into sentences and tokens,
looks up the GloVe vectors, lets the trained tagger tag every token, and joins the tags to mentions.
It was trained on research abstracts (the NCBI Disease corpus). Its output is a research output and not
for clinical use.

The script prints one line per mention: where it begins and ends in the text (counted in characters),
and its words. It also runs inside the Docker image of this repository, without a network connection.

Java and TensorFlow write many technical messages while they start. They are hidden; --messages shows them.
"""
import argparse
import os
import platform
import sys
from pathlib import Path

# Tell Spark where Java is, and which Python its helper processes should use (as in the notebooks).
java_folder = Path(sys.prefix) / "lib" / "jvm"
if "JAVA_HOME" not in os.environ and java_folder.exists():
    os.environ["JAVA_HOME"] = str(java_folder)
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

PIPELINE = Path("models") / "pipeline_glove_100d"       # written by notebook 04


def start_spark():
    """A Spark session with Spark NLP in it."""
    on_arm = platform.machine() in ("aarch64", "arm64")
    jars_folder = os.environ.get("SPARK_NLP_JARS")
    if jars_folder and any(Path(jars_folder).glob("*.jar")):
        # Inside the Docker image: the Java files of Spark NLP were downloaded when the image was built.
        # Spark is pointed at these files directly, so that it does not ask the internet for anything.
        from pyspark.sql import SparkSession
        jars = ",".join(str(path) for path in sorted(Path(jars_folder).glob("*.jar")))
        return (SparkSession.builder.appName("run_ner").master("local[*]")
                .config("spark.driver.memory", "4G")
                .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
                .config("spark.kryoserializer.buffer.max", "2000M")
                .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
                .config("spark.ui.enabled", "false")
                .config("spark.jars", jars).getOrCreate())
    # Everywhere else: Spark NLP's own start, which fetches its Java files on the first run.
    import sparknlp
    return sparknlp.start(apple_silicon=on_arm and platform.system() == "Darwin",
                          aarch64=on_arm and platform.system() == "Linux",
                          params={"spark.driver.host": "127.0.0.1", "spark.driver.bindAddress": "127.0.0.1"})


def find_mentions(light_pipeline, text):
    """The disease mentions of a text: a list of (begin, end, words). text[begin:end] is the mention."""
    result = light_pipeline.fullAnnotate(text)[0]
    # Spark NLP counts the last character of a mention as its end; Python slices need one more.
    return [(chunk.begin, chunk.end + 1, chunk.result) for chunk in result["chunk"]]


def main():
    parser = argparse.ArgumentParser(description="Disease mentions in a text file, found by the saved Spark NLP pipeline.")
    parser.add_argument("text_file", help="a plain text file")
    parser.add_argument("--pipeline", default=str(PIPELINE), help="the folder of the saved pipeline")
    parser.add_argument("--messages", action="store_true", help="show the messages of Java and TensorFlow")
    args = parser.parse_args()
    if not Path(args.pipeline).exists():
        raise SystemExit(f"The saved pipeline is not there: {args.pipeline}. Notebook 04_pipeline_on_plain_text.ipynb writes it.")
    text = Path(args.text_file).read_text(encoding="utf-8")

    # While Spark starts and the pipeline is loaded, the output and error channels (numbers 1 and 2) are pointed
    # at nothing, so that only the result appears; Java keeps them that way. Afterwards they are put back.
    sys.stdout.flush()
    normal_places = [os.dup(1), os.dup(2)]
    if not args.messages:
        nowhere = open(os.devnull, "w")
        os.dup2(nowhere.fileno(), 1)
        os.dup2(nowhere.fileno(), 2)
    try:
        spark = start_spark()
        spark.sparkContext.setLogLevel("ERROR")
        from pyspark.ml import PipelineModel
        from sparknlp.base import LightPipeline

        # A LightPipeline runs the saved pipeline on plain Python strings, without a Spark table: right for one text.
        light_pipeline = LightPipeline(PipelineModel.load(args.pipeline))
        mentions = find_mentions(light_pipeline, text)
    finally:
        sys.stdout.flush()
        for channel, normal_place in zip((1, 2), normal_places):
            os.dup2(normal_place, channel)
            os.close(normal_place)

    print(f"{args.text_file}: {len(text):,} characters, {len(mentions)} disease mentions")
    print(f"{'begin':>6} {'end':>6}  mention")
    for begin, end, words in mentions:
        assert " ".join(text[begin:end].split()) == " ".join(words.split()), "a mention does not sit where it should"
        print(f"{begin:6d} {end:6d}  {text[begin:end]}")
    spark.stop()


if __name__ == "__main__":
    main()
