#!/bin/sh
# Download questions about paragraphs from Wikipedia into a directory, unless they're
# already there.
#
#   download.sh <directory>
#
# This is SQuAD 1.1, by Pranav Rajpurkar and others at Stanford University, from
# https://rajpurkar.github.io/SQuAD-explorer. It's licensed under CC BY-SA 4.0.
set -eu

DIR="${1:?usage: download.sh <directory>}"
URL=https://rajpurkar.github.io/SQuAD-explorer/dataset

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1
}

# Use another name until it's been checked, so an interrupted run isn't mistaken for a
# complete one
download() {
    [ -f "$DIR/$1" ] && return 0
    echo "Downloading $1 ($3) from $URL"
    if curl -fL --progress-bar --retry 2 --connect-timeout 20 -o "$DIR/$1.tmp" "$URL/$1" && [ "$(sha256 "$DIR/$1.tmp")" = "$2" ]; then
        mv "$DIR/$1.tmp" "$DIR/$1"
        return 0
    fi
    rm -f "${DIR:?}/${1:?}.tmp"
    echo "Could not download $1, or its checksum is wrong" >&2
    return 1
}

mkdir -p "$DIR"
download train-v1.1.json 3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955 "30 MB"
download dev-v1.1.json 95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9 "5 MB"
