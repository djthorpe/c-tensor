#!/bin/sh
# Download questions and answers to train on into a directory, unless they're already
# there.
#
#   download.sh <directory>
#
# This is databricks-dolly-15k, written by the employees of Databricks, from
# https://huggingface.co/datasets/databricks/databricks-dolly-15k. Some of it includes
# text from Wikipedia. It's licensed under CC BY-SA 3.0.
set -eu

DIR="${1:?usage: download.sh <directory>}"
NAME=databricks-dolly-15k.jsonl
URL="https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/$NAME"
WANT=2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1
}

[ -f "$DIR/$NAME" ] && exit 0
mkdir -p "$DIR"
echo "Downloading $NAME (13 MB) from $URL"

# Use another name until it's been checked, so an interrupted run isn't mistaken
# for a complete one
if curl -fL --progress-bar --retry 2 --connect-timeout 20 -o "$DIR/$NAME.tmp" "$URL" && [ "$(sha256 "$DIR/$NAME.tmp")" = "$WANT" ]; then
    mv "$DIR/$NAME.tmp" "$DIR/$NAME"
    exit 0
fi
rm -f "${DIR:?}/${NAME:?}.tmp"
echo "Could not download $NAME, or its checksum is wrong" >&2
exit 1
