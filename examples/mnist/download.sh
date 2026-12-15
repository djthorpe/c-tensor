#!/bin/sh
# Download the MNIST files into a directory, skipping any already there.
#
#   download.sh <directory>
#
# The original site is unreliable, so this tries two mirrors. Each file is
# checked against a known SHA-256 before it's unpacked.
set -eu

DIR="${1:?usage: download.sh <directory>}"
MIRRORS="https://ossci-datasets.s3.amazonaws.com/mnist https://storage.googleapis.com/cvdf-datasets/mnist"

sha256() {
    if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1
}

fetch() {
    name="$1" want="$2"
    [ -f "$DIR/$name" ] && return 0
    for mirror in $MIRRORS; do
        echo "Downloading $mirror/$name.gz"
        if curl -fsSL --retry 2 --connect-timeout 20 -o "$DIR/$name.gz" "$mirror/$name.gz" &&
            [ "$(sha256 "$DIR/$name.gz")" = "$want" ]; then
            # Unpack under another name, so an interrupted run isn't mistaken
            # for a finished one
            gunzip -c "$DIR/$name.gz" >"$DIR/$name.tmp"
            mv "$DIR/$name.tmp" "$DIR/$name"
            rm "$DIR/$name.gz"
            return 0
        fi
        echo "  failed, or the checksum is wrong" >&2
        rm -f "$DIR/$name.gz"
    done
    echo "Could not download $name" >&2
    exit 1
}

mkdir -p "$DIR"
fetch train-images-idx3-ubyte 440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609
fetch train-labels-idx1-ubyte 3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c
fetch t10k-images-idx3-ubyte 8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6
fetch t10k-labels-idx1-ubyte f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6
