#!/bin/sh
# Download some books from Project Gutenberg into a directory, and tidy them up.
# Any already there are skipped.
#
#   download.sh <directory>
#
# The books are old enough to be out of copyright in most of the world. What
# Project Gutenberg adds at the start and end of each is removed. They correct
# mistakes from time to time, so a later download can be slightly different.
set -eu

DIR="${1:?usage: download.sh <directory>}"

# Keep what's between the markers, and fail unless both are there. Use plain quotes and dashes, and remove the
# underscores which stand for italics.
tidy() {
    tr -d '\r' | LC_ALL=C sed -e "s/’/'/g" -e "s/‘/'/g" -e 's/“/"/g' -e 's/”/"/g' -e 's/—/--/g' -e 's/…/.../g' -e 's/_//g' |
        LC_ALL=C awk '/^\*\*\* ?END OF/ { ended = 1; exit } started { print } /^\*\*\* ?START OF/ { started = 1 } END { if (!started || !ended) exit 1 }'
}

# The lines of a novel are broken to fit on a page. Join them, so that there's
# one line for each paragraph, with a blank line in between.
prose() {
    LC_ALL=C awk 'BEGIN { RS = ""; FS = "\n" } { gsub(/\n */, " "); sub(/^ +/, ""); gsub(/\[Illustration[^]]*\] */, ""); if ($0 != "") print $0 "\n" }'
}

# In a play, where a line ends matters. Only remove extra blank ones.
play() {
    LC_ALL=C awk '/^ *$/ { blank = 1; next } { if (blank && n++) print ""; blank = 0; sub(/^ +/, ""); print }'
}

fetch() {
    number="$1" name="$2" layout="$3"
    [ -f "$DIR/$name.txt" ] && return 0
    url="https://www.gutenberg.org/cache/epub/$number/pg$number.txt"
    echo "Downloading $name.txt from $url"
    # Use other names until it's finished, so an interrupted run isn't mistaken
    # for a complete one
    if curl -fsSL --retry 2 --connect-timeout 20 -o "$DIR/$name.raw" "$url" && tidy <"$DIR/$name.raw" >"$DIR/$name.tidy"; then
        "$layout" <"$DIR/$name.tidy" >"$DIR/$name.tmp"
        mv "$DIR/$name.tmp" "$DIR/$name.txt"
        rm -f "$DIR/$name.raw" "$DIR/$name.tidy"
        sleep 1 # Don't hurry a free service
        return 0
    fi
    rm -f "$DIR/$name.raw" "$DIR/$name.tidy"
    echo "Could not download $name" >&2
    exit 1
}

mkdir -p "$DIR"
fetch 100 shakespeare play             # The complete works
fetch 98 two_cities prose              # Charles Dickens
fetch 730 oliver_twist prose           # Charles Dickens
fetch 766 david_copperfield prose      # Charles Dickens
fetch 1400 great_expectations prose    # Charles Dickens
fetch 768 wuthering_heights prose      # Emily Brontë
fetch 1260 jane_eyre prose             # Charlotte Brontë
fetch 158 emma prose                   # Jane Austen
fetch 161 sense_and_sensibility prose  # Jane Austen
