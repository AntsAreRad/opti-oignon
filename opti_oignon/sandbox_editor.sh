#!/bin/sh
# Stands in the sandbox for the editors that wait for a keyboard: there is none, and they would wait until their time is
# up. One given commands of its own (-c, -es, +...) or asked about itself runs, for ten seconds at most.
name=${0##*/}
PATH=/usr/local/bin:/usr/bin:/bin
for one in "$@"; do
    case $one in
        -[eE]* | -s | -c | --cmd | -S | +* | --headless | --version | --help | -h)
            timeout -k 1 10 "$name" "$@"
            ended=$?
            [ "$ended" -eq 124 ] || [ "$ended" -eq 137 ] || exit "$ended"
            break
            ;;
    esac
done
echo "$name is an editor that waits for a keyboard, and there is none here: it was not left waiting. To read a file," \
    "call the view tool with its path; to change one, call str_replace or create_file." >&2
exit 1
