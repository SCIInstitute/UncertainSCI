#!/usr/bin/env bash
#
# Create one conda environment per supported Python version for testing
# UncertainSCI.
#
# The supported versions are read from the "Programming Language :: Python ::
# 3.x" classifiers in pyproject.toml, so adding or dropping a version there is
# all that is needed to change the set of environments.  Each environment gets
# an editable install of the package with the "dev" extras (pytest, flake8,
# sphinx, ...), so tests run against the working tree.
#
# Python 3.12 is the primary target; 3.13 and 3.14 are fully supported.  The
# primary environment is created first.
#
# Usage:
#   scripts/conda-create-test-envs.sh [-f] [-p PREFIX] [-e EXTRAS] [VERSION ...]
#
#   -f          Remove and recreate environments that already exist (default:
#               skip them).
#   -p PREFIX   Environment name prefix (default: uncertainsci).  Environments
#               are named PREFIX-pyXYZ, e.g. uncertainsci-py312.
#   -e EXTRAS   Optional-dependency groups to install (default: dev).  Pass an
#               empty string to install only the core dependencies.
#   VERSION     Python versions to create, e.g. 3.13 (default: every version
#               listed in pyproject.toml).
#
# Afterwards, run the tests in each environment with, for example:
#   conda run -n uncertainsci-py313 python -m pytest tests

set -euo pipefail

PRIMARY_VERSION="3.12"

prefix="uncertainsci"
extras="dev"
force=0

usage() {
    sed -n '/^# Usage:/,/^# Afterwards/p' "$0" | sed '$d; s/^# \{0,1\}//'
}

while getopts ":fp:e:h" opt; do
    case "${opt}" in
        f) force=1 ;;
        p) prefix="${OPTARG}" ;;
        e) extras="${OPTARG}" ;;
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

if [[ -n "${extras}" ]]; then
    install_target="${repo_root}[${extras}]"
else
    install_target="${repo_root}"
fi

env_exists() {
    conda env list | awk '{print $1}' | grep -qxF "$1"
}

created=()
skipped=()
for v in "${versions[@]}"; do
    name="${prefix}-py${v//./}"
    label="Python ${v}"
    [[ "${v}" == "${PRIMARY_VERSION}" ]] && label+=" (primary)"

    echo
    echo "==> ${name}: ${label}"

    if env_exists "${name}"; then
        if [[ ${force} -eq 1 ]]; then
            echo "    removing existing environment"
            conda env remove -y -n "${name}"
        else
            echo "    already exists; skipping (use -f to recreate)"
            skipped+=("${name}")
            continue
        fi
    fi

    conda create -y -n "${name}" "python=${v}" pip
    conda run --no-capture-output -n "${name}" \
        python -m pip install --upgrade pip
    conda run --no-capture-output -n "${name}" \
        python -m pip install -e "${install_target}"
    conda run --no-capture-output -n "${name}" \
        python -c "import sys, UncertainSCI; print('    OK:', sys.version.split()[0], UncertainSCI.__file__)"
    created+=("${name}")
done

echo
echo "Created: ${created[*]:-(none)}"
echo "Skipped: ${skipped[*]:-(none)}"
