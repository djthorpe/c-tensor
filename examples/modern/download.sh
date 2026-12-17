#!/bin/sh
# Download SmolLM2-135M-Instruct into a directory, unless it's already there.
#
#   download.sh <directory>
#
# The weights were published by Hugging Face. This is a copy of them in a GGUF file, made
# by bartowski from https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct, which is
# under the Apache 2.0 licence.
set -eu

DIR="${1:?usage: download.sh <directory>}"
NAME=SmolLM2-135M-Instruct-f16.gguf
URL="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/$NAME"
WANT=f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1
}

[ -f "$DIR/$NAME" ] && exit 0
mkdir -p "$DIR"
echo "Downloading $NAME (270 MB) from $URL"

# Use another name until it's been checked, so an interrupted run isn't mistaken
# for a complete one
if curl -fL --progress-bar --retry 2 --connect-timeout 20 -o "$DIR/$NAME.tmp" "$URL" && [ "$(sha256 "$DIR/$NAME.tmp")" = "$WANT" ]; then
    mv "$DIR/$NAME.tmp" "$DIR/$NAME"
    exit 0
fi
rm -f "$DIR/$NAME.tmp"
echo "Could not download $NAME, or its checksum is wrong" >&2
exit 1
