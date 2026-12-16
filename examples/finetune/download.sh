#!/bin/sh
# Download facts to teach GPT-2 into a directory, unless they're already there.
#
#   download.sh <directory>
#
# The countries and their capitals are from GeoNames (https://www.geonames.org),
# licensed under CC BY 4.0. The articles are from the Simple English Wikipedia
# (https://simple.wikipedia.org), by its contributors, licensed under CC BY-SA 4.0.
# People improve both all the time, so they can be a little different on another day.
set -eu

DIR="${1:?usage: download.sh <directory>}"
COUNTRIES=https://download.geonames.org/export/dump/countryInfo.txt
ARTICLES="Alexander_Graham_Bell Telephone Bread Baking Canberra Neil_Armstrong"
WIKIPEDIA="https://simple.wikipedia.org/w/api.php?action=query&format=xml&prop=extracts&explaintext=1&titles="

# Download a file which must have some text in it. It has another name until it's been
# checked, so an interrupted run isn't mistaken for a complete one.
download() {
    [ -f "$DIR/$1" ] && return 0
    echo "Downloading $1"
    if curl -fsSL --retry 2 --connect-timeout 20 -o "$DIR/$1.tmp" "$2" && grep -q "$3" "$DIR/$1.tmp"; then
        mv "$DIR/$1.tmp" "$DIR/$1"
        return 0
    fi
    rm -f "$DIR/$1.tmp"
    echo "Could not download $1 from $2" >&2
    return 1
}

mkdir -p "$DIR"
download countryInfo.txt "$COUNTRIES" "Canberra"
for NAME in $ARTICLES; do
    download "$NAME.xml" "$WIKIPEDIA$NAME" "</extract>"
done
