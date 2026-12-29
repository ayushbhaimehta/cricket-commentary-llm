#!/usr/bin/env bash
# Runs apigeelint on the packed bundles. Not on the folders: only the packed ones hold the OpenAPI file that a policy refers to.
#
#   python gateway/tools/build.py bundle --out build/bundles && bash gateway/tools/lint.sh build/bundles
#
# APIGEELINT is the command to run, by default "apigeelint". Errors fail, warnings are only shown.
set -euo pipefail

[ $# = 1 ] && [ -d "$1" ] || { echo "usage: $0 FOLDER_MADE_BY_BUILD_PY_BUNDLE" >&2; exit 2; }
read -ra lint <<<"${APIGEELINT:-apigeelint}"

# Mistakes of apigeelint 2.85.1 itself, each excused for one policy file and one message, so the same rule still counts elsewhere:
#   PO035 stops on a Quota that takes its limit from an OAuthV2 policy, because it reads the element <Operation> as text. build.py
#         checks that reference instead.
#   PO029 and PO028 do not know the policy type ParsePayload, which Apigee's MCP proxies need. PO028 stops there.
excused() { # BUNDLE: a pattern for the lines that may be ignored
  case "$1" in
    commentary-v1) echo 'policies[/\\]Q-Requests\.xml:[0-9:]+ Could not inspect policies .*\[Error/PO035\]$' ;;
    commentary-mcp-v1)
      echo 'policies[/\\]Q-ListCalls\.xml:[0-9:]+ Could not inspect policies .*\[Error/PO035\]$|policies[/\\]PP-Mcp\.xml:[0-9:]+ The policy type \(ParsePayload\) is not recognized \[Error/PO029\]$|^plugin error: PO028-.*reading .profiles.'
      ;;
    *) echo '^$' ;;
  esac
}

failed=0
for zip in "$1"/sharedflows/*.zip "$1"/proxies/*.zip; do
  name="$(basename "$zip" .zip)"
  echo "== $name"
  code=0
  output="$("${lint[@]}" --norc --profile apigeex --formatter unix.js --path "$zip" 2>&1)" || code=$?
  # A rule that stopped has checked nothing, so it counts as an error too.
  found="$(grep -E '\[Error/|^plugin error:' <<<"$output" || true)"
  left="$(grep -Ev "$(excused "$name")" <<<"$found" || true)"
  grep -E '\[(Error|Warning)/|^plugin error:|^[0-9]+ problems?' <<<"$output" || true
  if [ -n "$left" ]; then
    printf 'FAILED:\n%s\n' "$left"
    failed=1
  elif ! grep -Eq '^[0-9]+ problems?' <<<"$output" || { [ "$code" != 0 ] && [ -z "$found" ]; }; then
    printf 'FAILED: apigeelint did not finish (exit code %s)\n%s\n' "$code" "$output"
    failed=1
  fi
done
exit "$failed"
