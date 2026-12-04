#!/usr/bin/env bash
#
# Run UncertainSCI's developer-side CI checks locally, in the conda
# environments made by scripts/conda-create-test-envs.sh.
#
# The checks mirror the GitHub workflows:
#   test   .github/workflows/test.yml   pytest with coverage, once per Python
#                                       version
#   lint   .github/workflows/lint.yml   flake8, syntax errors and undefined
#                                       names only
#   style  .github/workflows/style.yml  autopep8 formatting check, then flake8
#                                       style and complexity
#
# Lint and style run once, in the primary (Python 3.12) environment, as in CI.
# They check the Python files git would see in a fresh checkout plus any new,
# untracked files that are not ignored, so stray local files (build output,
# scratch data) do not cause failures that CI would not see.  Unlike CI, the
# style check does not rewrite files: it prints the autopep8 diff instead.
#
# Every selected check runs even if an earlier one fails (unless -x is given),
# and the script exits non-zero if any check failed.
#
# Usage:
#   scripts/conda-run-checks.sh [-x] [-F] [-p PREFIX] [-c CHECKS] [VERSION ...]
#
#   -x          Stop at the first failing check.
#   -F          Fix formatting: apply autopep8 in place instead of only
#               reporting the diff.  flake8 still runs afterwards.
#   -p PREFIX   Environment name prefix (default: uncertainsci).  Environments
#               are named PREFIX-pyXYZ, e.g. uncertainsci-py312.
#   -c CHECKS   Comma-separated checks to run, from test, lint and style
#               (default: test,lint,style).
#   VERSION     Python versions to run the tests under, e.g. 3.13 (default:
#               every version listed in pyproject.toml).
#
# Examples:
#   scripts/conda-run-checks.sh                 # everything
#   scripts/conda-run-checks.sh -c lint,style   # quick pre-commit check
#   scripts/conda-run-checks.sh -c test 3.14    # tests on Python 3.14 only

set -uo pipefail

PRIMARY_VERSION="3.12"

# Settings shared with the workflows; keep these in step with lint.yml and
# style.yml.
EXCLUDE_REGEX='^(build/|docs/tutorials/copied/)|\.egg-info/'
FLAKE8_EXCLUDE='build,docs/tutorials/copied,*.egg-info'
MAX_LINE_LENGTH=120
MAX_COMPLEXITY=10

prefix="uncertainsci"
checks="test,lint,style"
stop_on_failure=0
fix=0

usage() {
    sed -n '/^# Usage:/,/^# Examples/p' "$0" | sed '$d; s/^# \{0,1\}//'
}

while getopts ":xFp:c:h" opt; do
    case "${opt}" in
        x) stop_on_failure=1 ;;
        F) fix=1 ;;
        p) prefix="${OPTARG}" ;;
        c) checks="${OPTARG}" ;;
        h) usage; exit 0 ;;
        :) echo "error: -${OPTARG} requires an argument" >&2; usage >&2; exit 2 ;;
        *) echo "error: unknown option -${OPTARG}" >&2; usage >&2; exit 2 ;;
    esac
done
shift $((OPTIND - 1))

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pyproject="${repo_root}/pyproject.toml"

if ! command -v conda > /dev/null 2>&1; then
    echo "error: conda not found on PATH" >&2
    exit 1
fi
if [[ ! -f "${pyproject}" ]]; then
    echo "error: ${pyproject} not found" >&2
    exit 1
fi

IFS=',' read -r -a selected <<< "${checks}"
for c in "${selected[@]}"; do
    case "${c}" in
        test|lint|style) ;;
        *) echo "error: unknown check '${c}' (choose from test, lint, style)" >&2; exit 2 ;;
    esac
done
wants() {
    [[ " ${selected[*]} " == *" $1 "* ]]
}

# Supported versions from the classifiers, primary first, then ascending.
mapfile -t supported < <(
    grep -oE '"Programming Language :: Python :: 3\.[0-9]+"' "${pyproject}" \
        | grep -oE '3\.[0-9]+' \
        | sort -t. -k2,2n -u
)
if [[ ${#supported[@]} -eq 0 ]]; then
    echo "error: no Python version classifiers found in ${pyproject}" >&2
    exit 1
fi

if [[ $# -gt 0 ]]; then
    versions=("$@")
    for v in "${versions[@]}"; do
        if [[ ! " ${supported[*]} " == *" ${v} "* ]]; then
            echo "error: Python ${v} is not listed as supported in pyproject.toml" \
                "(supported: ${supported[*]})" >&2
            exit 2
        fi
    done
else
    versions=()
    [[ " ${supported[*]} " == *" ${PRIMARY_VERSION} "* ]] && versions+=("${PRIMARY_VERSION}")
    for v in "${supported[@]}"; do
        [[ "${v}" != "${PRIMARY_VERSION}" ]] && versions+=("${v}")
    done
fi

env_name() {
    echo "${prefix}-py${1//./}"
}

env_exists() {
    conda env list | awk '{print $1}' | grep -qxF "$1"
}

# Check that every environment we need exists before running anything.
needed=()
if wants test; then
    for v in "${versions[@]}"; do needed+=("$(env_name "${v}")"); done
fi
if wants lint || wants style; then
    needed+=("$(env_name "${PRIMARY_VERSION}")")
fi
missing=()
for name in $(printf '%s\n' "${needed[@]}" | sort -u); do
    env_exists "${name}" || missing+=("${name}")
done
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "error: missing conda environments: ${missing[*]}" >&2
    echo "       create them with scripts/conda-create-test-envs.sh" >&2
    exit 1
fi

cd "${repo_root}" || exit 1

# Python files CI would see, plus new untracked ones, minus the CI excludes.
mapfile -t py_files < <(
    git ls-files --cached --others --exclude-standard -- '*.py' \
        | grep -vE "${EXCLUDE_REGEX}" \
        | while IFS= read -r f; do [[ -f "${f}" ]] && echo "${f}"; done
)

in_env() {
    local name="$1"; shift
    # conda run echoes the whole failing command line (every file name) to
    # stderr on a non-zero exit; drop that line, the check reports the failure.
    conda run --no-capture-output -n "${name}" "$@" \
        2> >(grep -v '^ERROR conda.cli.main_run' >&2)
}

passed=()
failed=()

# run_check LABEL COMMAND...: run a check, record the result, honour -x.
run_check() {
    local label="$1"; shift
    echo
    echo "==> ${label}"
    if "$@"; then
        echo "    PASS: ${label}"
        passed+=("${label}")
    else
        echo "    FAIL: ${label}"
        failed+=("${label}")
        if [[ ${stop_on_failure} -eq 1 ]]; then
            summary
            exit 1
        fi
    fi
}

summary() {
    echo
    echo "Passed: ${passed[*]:-(none)}"
    echo "Failed: ${failed[*]:-(none)}"
}

check_test() {
    in_env "$1" python -m pytest --cov=UncertainSCI
}

check_lint() {
    in_env "$1" flake8 "${py_files[@]}" \
        --extend-exclude="${FLAKE8_EXCLUDE}" --count \
        --select=E9,F63,F7,F82 --show-source --statistics
}

check_format() {
    if [[ ${fix} -eq 1 ]]; then
        in_env "$1" autopep8 --in-place \
            --max-line-length="${MAX_LINE_LENGTH}" "${py_files[@]}"
    else
        # --exit-code makes autopep8 return 2 when it would change something.
        in_env "$1" autopep8 --diff --exit-code \
            --max-line-length="${MAX_LINE_LENGTH}" "${py_files[@]}" || {
            echo "    Code is not autopep8-formatted; rerun with -F to fix." >&2
            return 1
        }
    fi
}

check_style() {
    in_env "$1" flake8 "${py_files[@]}" \
        --extend-exclude="${FLAKE8_EXCLUDE}" --count \
        --max-complexity="${MAX_COMPLEXITY}" \
        --max-line-length="${MAX_LINE_LENGTH}" \
        --extend-select=W503 --statistics
}

primary_env="$(env_name "${PRIMARY_VERSION}")"

if wants lint; then
    run_check "lint (flake8 syntax, ${primary_env})" check_lint "${primary_env}"
fi
if wants style; then
    run_check "style (autopep8, ${primary_env})" check_format "${primary_env}"
    run_check "style (flake8, ${primary_env})" check_style "${primary_env}"
fi
if wants test; then
    for v in "${versions[@]}"; do
        name="$(env_name "${v}")"
        run_check "test (pytest, ${name})" check_test "${name}"
    done
fi

summary
[[ ${#failed[@]} -eq 0 ]]
