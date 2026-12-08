# The disease-mention pipeline in a container that needs no network connection when it runs.
#
# Build it in the repository folder, after notebook 04 has saved the pipeline to models/pipeline_glove_100d:
#     docker build -t disease-ner .
# Run it without a network:
#     docker run --rm --network none disease-ner                        (the sample text in the image)
#     docker run --rm --network none -v "$PWD/my_note.txt:/app/note.txt" disease-ner note.txt
#
# Java 11 comes from the Temurin image, Python 3.11 from the slim image.
FROM eclipse-temurin:11-jre AS java
FROM python:3.11-slim
COPY --from=java /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk
ENV PATH="/opt/java/openjdk/bin:${PATH}"
ENV PYTHONUNBUFFERED=1
# ps is needed by Spark's start scripts
RUN apt-get update && apt-get install -y --no-install-recommends procps && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pyspark==3.5.1 spark-nlp==7.0.1 numpy==2.4.6

# Without a network a container cannot look up its own name. Spark is told its address and name here.
ENV SPARK_LOCAL_IP=127.0.0.1
ENV SPARK_LOCAL_HOSTNAME=localhost

WORKDIR /app
# Warm-up: Spark NLP is started once while the image is built. That downloads its Java files into the image.
RUN python -c "import platform, sparknlp; sparknlp.start(aarch64=platform.machine() in ('aarch64', 'arm64')).stop()"
# From here on Spark is pointed at the downloaded files, so that a run asks the internet for nothing.
ENV SPARK_NLP_JARS=/root/.ivy2/jars

COPY models/pipeline_glove_100d /app/models/pipeline_glove_100d
COPY examples /app/examples
COPY run_ner.py docker_entrypoint.sh /app/
ENTRYPOINT ["/app/docker_entrypoint.sh"]
CMD ["examples/sample_note.txt"]
