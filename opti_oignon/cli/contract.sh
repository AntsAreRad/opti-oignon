# What a task changed, and what its check saw of it, looked at in the workspace of "oo code".
#
# Run by both programs of the command, with these set before it:
#   MODE   "list" after a run, before its check: what the task changed
#          "try" once the check passed: the check again, without the change
#          "mark" what KEEP names, before a task; "kept" whether it is still the same
#   NAME   the copy's folder; CHECK the check; LIMIT the seconds "try" may take
#   KEEP   one name or pattern a line; MARKS the digest "mark" gave each, a line each
#   SEAL   the digest of the copy kept before the task; LISTED the one "list" gave
# Prints rows "oo-contract <TAB> word <TAB> name", then "oo-contract-ended". Nothing a check, a file's name or a
# failing command prints can be one of them.
exec 3>&1 2> /dev/null
KEPT=.agent/undo; mkdir -p "$KEPT"; END=$((SECONDS + LIMIT)); MOST=12; SHOWN=20
declare -A COUNT=()
tell() {
  local name=${2:0:150}
  COUNT[$1]=$((${COUNT[$1]:-0} + 1))
  [ "${COUNT[$1]}" -gt "$SHOWN" ] || printf 'oo-contract\t%s\t%s\n' "$1" "${name//[[:cntrl:]]/?}" >&3
}
over() {
  local word
  for word in "${!COUNT[@]}"; do
    [ "${COUNT[$word]}" -le "$SHOWN" ] || printf 'oo-contract\tmore:%s\t%d\n' "$word" $((COUNT[$word] - SHOWN)) >&3
  done
  echo oo-contract-ended >&3; exit 0
}
wipe() { [ ! -d "$1" ] || [ -L "$1" ] || chmod -R u+rwX -- "$1"; rm -fr -- "$1"; }
digest() { sha256sum < "$1" | cut -c1-64; }

# Every file under "$@", a row for its kind and mode or its target, another for its words.
rows() {
  # "$@" may start with -H: a folder named through a link is read as what it leads to.
  find "$@" -type f -printf 'f%m  %p\0' -o -type l -printf 'l%l  %p\0' -o -printf '%y%m  %p\0'
  find "$@" -type f -print0 | xargs -0 -r sha256sum -z
}
# The names of the rows that are not in both files, each once.
apart() {
  local row name; local -A seen=()
  while IFS= read -r -d '' row; do
    row=${row#$'\t'}; name=${row#*  ./}
    [ -n "$name" ] && [ -z "${seen[$name]}" ] || continue
    seen[$name]=1; printf '%s\0' "$name"
  done < <(LC_ALL=C comm -z -3 "$1" "$2") | LC_ALL=C sort -z
}

# What one name or pattern of KEEP holds now; fails when nothing has that name inside the copy.
held() (
  cd -- "$NAME" || exit 1
  shopt -s nullglob dotglob globstar; IFS=
  asked=${1#./}; while [[ $asked == */ ]]; do asked=${asked%/}; done
  [[ $1 != /* && /$asked/ != */../* ]] || exit 1
  if [ -z "$asked" ] || [ "$asked" = . ]; then found=("")
  elif [ -e "$asked" ] || [ -L "$asked" ]; then found=("$asked")
  elif [[ $asked == *[*?[]* ]]; then found=($asked)
  else exit 1; fi
  [ ${#found[@]} -gt 0 ] || exit 1
  # A test run writes its caches beside the tests: they are no change to what is kept, unless one is itself named.
  caches='/(__pycache__|\.(pytest|mypy|ruff)_cache)(/|$)'
  [[ ! /$asked =~ $caches ]] || caches='^$'
  { find "${found[@]/#/./}" -maxdepth 0 -type l -printf 'l%l  %p\0'; rows -H "${found[@]/#/./}"; } |
    grep -zvE "$caches" | LC_ALL=C sort -zu
)

if [ "$MODE" = mark ]; then
  while IFS= read -r asked; do
    if held "$asked" > "$KEPT/mark"; then
      mark=$(digest "$KEPT/mark"); mv -f -- "$KEPT/mark" "$KEPT/kept-$mark"; tell marked "$mark"
    else tell nothing "$asked"; fi
  done <<< "$KEEP"
  over
fi

HERE=$(mktemp -d "$KEPT/try.XXXXXX") || exit 0
trap 'wipe "$HERE"' EXIT
WAS=$HERE/was; NOW=$HERE/now; mkdir -p "$WAS" "$NOW"

if [ "$MODE" = kept ]; then
  while IFS= read -r asked <&4 && IFS= read -r mark <&5; do
    if [ -z "$mark" ] || [ "$(digest "$KEPT/kept-$mark")" != "$mark" ]; then tell nothing_kept ""; over; fi
    held "$asked" > "$HERE/held"
    while IFS= read -r -d '' name; do tell moved "$name"; done < <(apart "$KEPT/kept-$mark" "$HERE/held")
  done 4<<< "$KEEP" 5<<< "$MARKS"
  over
fi

if [ "$(digest "$KEPT/before.tar")" != "$SEAL" ] || ! tar -xpf "$KEPT/before.tar" -C "$WAS"; then
  tell nothing_kept ""; over
fi

if [ "$MODE" = list ]; then
  LEFT='^d[0-7]{3,4}  |  \./(.*/)?(\.git|__pycache__|\.(pytest|mypy|ruff)_cache|node_modules|\.venv)(/|$)'
  files() { ( cd "$1" && rows . ) | grep -zvE "$LEFT" | LC_ALL=C sort -zu; }
  files "$WAS/$NAME" > "$HERE/a"; files "./$NAME" > "$HERE/b"
  apart "$HERE/a" "$HERE/b" > "$KEPT/changed"
  tell listed "$(digest "$KEPT/changed")"
  over
fi

[ "$(digest "$KEPT/changed")" = "$LISTED" ] || { tell nothing_kept ""; over; }

# The check's own files: its tests, the settings and the scripts that say what it does.
own() {
  local base=${1##*/}
  [[ /$1 =~ /(tests?|__tests__)/ ]] && return 0
  [[ $base =~ ^(test_.*|.*[_.](test|tests|spec)\..*|.*Tests?\.(java|kt|cs)|conftest\.py)$ ]] && return 0
  [[ $base =~ ^((pytest|tox)\.ini|noxfile\.py|setup\.cfg|pyproject\.toml|package\.json|(GNU)?[Mm]akefile|justfile)$ ]] &&
    return 0
  [[ $base =~ ^(jest|vitest|karma|playwright|eslint|prettier)\.config\. ]] && return 0
  [[ $base =~ ^\.(mocha|coverage|babel|eslint|prettier)rc ]] && return 0
  [[ $base =~ ^\.?((ruff|mypy|flake8|pylint|clippy|rustfmt)(rc|\.toml|\.ini)?|biome\.json|tsconfig.*\.json)$ ]] && return 0
  [[ $CHECK == *"$base"* ]] && [[ $base =~ \.((ba)?sh|mk)$ || $base =~ (^|[._-])(tests?|checks?|ci)([._-]|$) ]]
}
# A file the check calls by its name, and no test of its own: it may be the work, or what judges it.
named() {
  local word rest
  rest=${CHECK//[^[:alnum:]_.\/-]/ }
  for word in $rest; do [ "${word#./}" != "$1" ] && [ "${word##*/}" != "${1##*/}" ] || return 0; done
  return 1
}
work=(); own=()
while IFS= read -r -d '' name; do
  if own "$name"; then own+=("$name"); else work+=("$name"); fi
done < "$KEPT/changed"
[ $((${#work[@]} + ${#own[@]})) -gt 0 ] || over
if [ ${#work[@]} -eq 0 ]; then
  for name in "${own[@]}"; do tell only_own "$name"; done
  over
fi
cp -a -- "$NAME" "$NOW/" || { tell no_room ""; over; }
PLACE=$(realpath -- "$NOW/$NAME")

# The check in the second copy, as it is now; what it left running is ended. 124 past the time, 125 not run.
passes() {
  local left=$((END - SECONDS)) pid code
  [ "$left" -gt 0 ] || return 124
  [ -d "$NOW/$NAME" ] || return 125
  ( cd "$NOW/$NAME" && exec timeout -k 1 "$left" bash -c "$CHECK" ) > /dev/null 2>&1 3>&- < /dev/null &
  pid=$!; wait "$pid"; code=$?
  kill -KILL -- "-$pid"
  [ "$code" -ne 137 ] || code=124
  return "$code"
}
# Make one file of the second copy the one of "$1", its age made new for what builds by age. A name that now leads
# out of the second copy, through a link, is left alone.
take() {
  local from="$1/$NAME/$2" to="$NOW/$NAME/$2" up=$PLACE
  [[ $2 != */* ]] || up=$PLACE/${2%/*}
  if [ "$(realpath -m -- "$up")" != "$up" ]; then [ "$1" = . ] || PARTLY=1; return; fi
  wipe "$to"; wipe "$up/__pycache__"
  if [ -L "$from" ] || [ -f "$from" ]; then
    mkdir -p -- "$up" && cp -Pp -- "$from" "$to" && touch -h -- "$to"
  fi
}
# Whether a file could not be put back as it was: nothing is told then from the check.
PARTLY=
back() { local f; PARTLY=; for f in "$@"; do take "$WAS" "$f"; done; }
forth() { local f; for f in "$@"; do take . "$f"; done; }
late() { [ -n "$PARTLY" ] || [ "$code" -eq 124 ] || [ "$code" -eq 125 ]; }

# First the second copy as the task left it: a check that fails there says nothing of either state.
passes; code=$?
if late; then tell late ""; over; fi
[ $code -eq 0 ] || { tell elsewhere ""; over; }

back "${work[@]}"; passes; code=$?
forth "${work[@]}"
if [ -n "$PARTLY" ]; then for name in "${work[@]}"; do tell untried "$name"; done; over; fi
if late; then tell late ""; over; fi
seen=$code
if [ "$seen" -eq 0 ]; then
  NOW=$HERE/none; mkdir -p "$NOW/$NAME"; passes; code=$?; NOW=$HERE/now
  if [ $code -eq 0 ]; then tell anywhere ""; over; fi
  tell unseen ""
else
  # The change back, the check passes again; without it again, it fails again: else it was not the change.
  passes; code=$?
  if late; then tell late ""; over; fi
  [ $code -eq 0 ] || { tell unsteady ""; over; }
  back "${work[@]}"; passes; code=$?
  forth "${work[@]}"
  if late; then tell late ""; over; fi
  [ $code -ne 0 ] || { tell unsteady ""; over; }
  tell seen ""
  for name in "${work[@]}"; do ! named "$name" || tell named "$name"; done
fi

if [ ${#own[@]} -gt 0 ]; then
  back "${own[@]}"; passes; code=$?
  word=own_holds
  if late; then word=untried
  elif [ $code -ne 0 ]; then word=own_fails
  elif [ "$seen" -ne 0 ]; then
    back "${work[@]}"; passes; code=$?
    forth "${work[@]}"
    if late; then word=untried; elif [ $code -eq 0 ]; then word=own_only; fi
  fi
  forth "${own[@]}"; PARTLY=
  if [ $word = own_fails ]; then
    passes; code=$?
    if late; then word=untried; elif [ $code -ne 0 ]; then tell unsteady ""; over; fi
  fi
  for name in "${own[@]}"; do tell $word "$name"; done
fi

if [ "$seen" -ne 0 ] && [ ${#work[@]} -gt 1 ]; then
  tried=0
  for name in "${work[@]}"; do
    if [ $tried -ge $MOST ]; then tell untried "$name"; continue; fi
    back "$name"; passes; code=$?
    forth "$name"
    if [ -n "$PARTLY" ]; then tell untried "$name"; continue; fi
    if late; then tried=$MOST; tell untried "$name"; continue; fi
    [ $code -ne 0 ] || tell blind "$name"
    tried=$((tried + 1))
  done
fi
over
