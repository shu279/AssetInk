#!/bin/sh
# Check a Japanese draft without changing the caller's working directory.
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: $0 DRAFT [ORIGINAL]" >&2
    exit 2
fi
for input in "$@"; do
    if [ ! -f "$input" ] || [ ! -r "$input" ]; then
        echo "Cannot read $input" >&2
        exit 2
    fi
done

skills="$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)"
scripts="$skills/write-and-edit-japanese/scripts"
export PYTHONDONTWRITEBYTECODE=1

# SSH and GUI sessions may have a minimal PATH.
run_check() {
    if [ -x "$skills/../.venv/bin/python" ]; then
        "$skills/../.venv/bin/python" "$@"
    elif command -v uv >/dev/null 2>&1; then
        uv run "$@"
    else
        echo "Install uv or set up .agents/.venv as described in write-replies-and-reports/SKILL.md." >&2
        exit 1
    fi
}

run_check "$scripts/lint.py" "$1" --genre tech --reading-load
run_check "$scripts/terms.py" "$1"
run_check "$scripts/calques.py" "$1"
if [ "$#" -eq 2 ]; then
    run_check "$scripts/newfacts.py" "$2" "$1"
fi
