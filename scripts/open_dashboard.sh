#!/usr/bin/env bash
# Open the difficulty model dashboard in the default browser.
#
# Usage: scripts/open_dashboard.sh [DATA_DIR]
#
# DATA_DIR is the pipeline's data folder. The default is osm_data/data of the
# main checkout, so the script also works from a git worktree. The script only
# opens the page; it does not build it.
set -euo pipefail

if [[ $# -gt 0 ]]; then
    data_dir=$1
else
    script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    # The git folder shared by all worktrees lies in the main checkout.
    git_dir=$(git -C "$script_dir" rev-parse --path-format=absolute --git-common-dir)
    data_dir=$(dirname "$git_dir")/osm_data/data
fi

page=$data_dir/model/difficulty_model_dashboard.html
if [[ ! -f $page ]]; then
    echo "No dashboard at: $page" >&2
    echo "Build it with: python difficulty_model/model_dashboard.py --data-dir \"$data_dir\"" >&2
    exit 1
fi

open "$page"
