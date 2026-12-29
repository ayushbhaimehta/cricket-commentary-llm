#!/usr/bin/env bash
# Makes a new key pair for signing access tokens and stores it in the key value map gateway-keys of one environment.
# The private key is kept in Apigee only. The temporary files here are deleted at the end.
#
#   ./load-jwt-keys.sh ORG ENV        once for test and once for prod: each gets its own pair
#
# Needs gcloud (signed in), openssl, curl and Python (on Windows, in Git Bash: export PYTHON=python). Entries that exist are not
# replaced.
set -euo pipefail

[ $# -eq 2 ] || { echo 'usage: load-jwt-keys.sh ORG ENV' >&2; exit 2; }
url="https://apigee.googleapis.com/v1/organizations/$1/environments/$2/keyvaluemaps/gateway-keys/entries"

umask 077
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out "$work/jwt-private-key" 2>/dev/null
openssl pkey -in "$work/jwt-private-key" -pubout -out "$work/jwt-public-key"
printf 'header = "Authorization: Bearer %s"\n' "$(gcloud auth print-access-token)" >"$work/auth"

for name in jwt-private-key jwt-public-key; do
  "${PYTHON:-python3}" -c 'import json, sys; print(json.dumps({"name": sys.argv[1], "value": open(sys.argv[2]).read()}))' \
    "$name" "$work/$name" >"$work/body"
  # Apigee repeats the value in its answer, so only the status is shown.
  status="$(curl -sS --max-time 60 -o /dev/null -w '%{http_code}' --config "$work/auth" \
    -H 'Content-Type: application/json' --data-binary "@$work/body" "$url")"
  echo "$name: HTTP $status"
  case "$status" in 200 | 201) ;; *) exit 1 ;; esac
done
