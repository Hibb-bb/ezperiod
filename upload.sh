#!/bin/bash
# Upload the files in dist/ to the Python package index (pypi.org). Run it yourself, in your own terminal:
#   /projects/bfrf/hibb/ezp/upload.sh
# It asks for an API token (pypi.org -> Account settings -> API tokens). The token is typed hidden and is
# not written to any file. A version number can be uploaded only once.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/twine ] || { python3 -m venv .venv && .venv/bin/pip -q install build twine; }
rm -rf dist build src/*.egg-info
.venv/bin/python -m build -q
.venv/bin/twine check dist/*
ls -1 dist
read -r -p "Upload these files to pypi.org? Type yes: " ok
[ "$ok" = "yes" ] || { echo "nothing uploaded"; exit 1; }
TWINE_USERNAME=__token__ .venv/bin/twine upload dist/*
