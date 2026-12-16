#!/bin/sh
# Download GPT-2 small into a directory, unless it's already there.
#
#   download.sh <directory>
#
# The weights were published by OpenAI. This is a copy of them in a GGUF file, made
# by mradermacher from https://huggingface.co/openai-community/gpt2, which is
# listed under the MIT licence.
set -eu

DIR="${1:?usage: download.sh <directory>}"
NAME=gpt2.f16.gguf
URL="https://huggingface.co/mradermacher/gpt2-GGUF/resolve/0cda0c2b1459ccd32256c6ddde9d230934112c1c/$NAME"
WANT=9fe9a48984acda9e18b8e469b360fed21d2e255ee1ab50168d5ecb406f366ca8

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1
}

[ -f "$DIR/$NAME" ] && exit 0
mkdir -p "$DIR"
echo "Downloading $NAME (330 MB) from $URL"

# Use another name until it's been checked, so an interrupted run isn't mistaken
# for a complete one
if curl -fL --progress-bar --retry 2 --connect-timeout 20 -o "$DIR/$NAME.tmp" "$URL" && [ "$(sha256 "$DIR/$NAME.tmp")" = "$WANT" ]; then
    mv "$DIR/$NAME.tmp" "$DIR/$NAME"
    exit 0
fi
rm -f "$DIR/$NAME.tmp"
echo "Could not download $NAME, or its checksum is wrong" >&2
exit 1
