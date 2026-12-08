#!/bin/sh
# Started inside the Docker image. Without a network a container cannot look up its own name,
# and Java asks for it. One line in the hosts file answers the question.
grep -q "$(hostname)" /etc/hosts || echo "127.0.0.1 $(hostname)" >> /etc/hosts
exec python run_ner.py "$@"
