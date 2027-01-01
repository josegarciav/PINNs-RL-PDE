#!/usr/bin/env bash
# Mutation score of one module (roadmap T6): how many small alterations of the module its tests catch.
#
#   score = caught / made
#
# - made: the alterations ("mutants") mutmut makes, one at a time: an operator or a constant
#   changed, a string altered, an argument dropped.
# - caught: those that make at least one of the given tests fail (or time out, or crash). A
#   mutant that none of the tests reaches counts as not caught.
# - A surviving mutant is code whose change no test notices: a missing test, or dead code.
#
# usage: scripts/mutation_score.sh MODULE TEST [TEST ...]
#   e.g. scripts/mutation_score.sh pinnrl/export.py tests/unit_tests/test_export.py
#
# It measures the last commit (HEAD), not the working tree, in a temporary git worktree with its
# own environment and mutmut 3.10.0, which is not a dependency of the package. It prints the
# score and the diff of every survivor and of every mutant no test reaches, then removes the
# worktree. MUTMUT_CHILDREN sets the number of workers (default 2). Needs fork(), so macOS or
# Linux.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
module="$1"
shift
repo="$(git rev-parse --show-toplevel)"
cd "$repo"
[ -f "$module" ] || { echo "no such module: $module" >&2; exit 2; }
for t in "$@"; do [ -e "$t" ] || { echo "no such test: $t" >&2; exit 2; }; done

work="$(mktemp -d "${TMPDIR:-/tmp}/pinnrl-mutation.XXXXXX")"
cleanup() { cd "$repo"; git worktree remove --force "$work/tree" >/dev/null 2>&1 || true; rm -rf "$work"; }
trap cleanup EXIT
git worktree add --quiet --detach "$work/tree" HEAD
cd "$work/tree"
uv sync --quiet --all-extras
uv pip install --quiet --python .venv/bin/python "mutmut==3.10.0"

tests=""
for t in "$@"; do tests="$tests\"$t\", "; done
cat >> pyproject.toml <<EOF

[tool.mutmut]
source_paths = ["pinnrl/"]
only_mutate = ["$module"]
also_copy = ["docs/", "README.md"]  # tests that read the docs
pytest_add_cli_args = ["-p", "no:cacheprovider", "-q"]
pytest_add_cli_args_test_selection = [${tests%, }]
EOF

echo "mutating $module against $*"
# one thread per worker; macOS's Objective-C runtime refuses some work after fork() without the flag
OMP_NUM_THREADS=1 OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES \
    .venv/bin/mutmut run --max-children "${MUTMUT_CHILDREN:-2}" > "$work/run.log" 2>&1 || {
    tail -c 4000 "$work/run.log" | tr '\r' '\n' | tail -20
    exit 1
}

.venv/bin/mutmut results --all true 2>/dev/null > "$work/results.txt"
awk -F': ' -v module="$module" '
    NF == 2 { n[$2]++; total++ }
    END {
        caught = n["killed"] + n["timeout"] + n["segfault"]
        made = total - n["skipped"]
        printf "%s: %d mutants, %d caught, %d survived, %d reached by no test", module, total, caught, n["survived"], n["no tests"]
        if (made > 0) printf "; score %.1f %%\n", 100 * caught / made; else printf "\n"
        # a test that fails, a run that times out, a process that crashes: a crash in every
        # mutant (a library that breaks after fork) would also read as caught, so say which
        printf "  caught by: a failing test %d, a timeout %d, a crash %d", n["killed"], n["timeout"], n["segfault"]
        for (s in n) if (s != "killed" && s != "timeout" && s != "segfault" && s != "survived" && s != "no tests") printf "; %s %d", s, n[s]
        printf "\n"
    }' "$work/results.txt"
{ grep -E ": (survived|no tests)$" "$work/results.txt" || true; } | sed 's/^ *//; s/: /:/' | while IFS=: read -r m state; do
    echo "--- $m ($state)"
    .venv/bin/mutmut show "$m" 2>/dev/null | grep '^[-+]' | grep -v '^+++\|^---'
done
