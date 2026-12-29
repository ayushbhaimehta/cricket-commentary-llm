#!/usr/bin/env bash
# Puts the gateway on an Apigee organisation: debug mask, shared flows, proxies, then a smoke test through the front door.
# If a step or the smoke test fails, the revisions and products that were there before come back and the exit code is 1.
#
#   bash gateway/tools/deploy.sh --org ORG --env test --host api.example.com --runtime-sa apigee-runtime@PROJECT.iam.gserviceaccount.com
#
#   --products        also create or update the API products in gateway/products. They belong to the whole organisation: with --env test
#                     this changes the limits in prod too, so without the option they stay as they are. The first deployment needs it.
#   --without PROXY   leave a proxy and its products out, for example commentary-mcp-v1 where there is no API hub
#   --free-trial      for infra/terraform/FREE_TRIAL.md: no product may ask for Gemini, and two demo products with small limits are added
#   --dry-run         print the commands and send nothing; needs neither a sign-in nor apigeecli
#
# Terraform (infra/terraform) must have made the environment, target servers, key value maps and service accounts before.
# Needs apigeecli 2.17, gcloud, curl and Python with PyYAML. Both tools use the application default credentials, so no key and
# no token is ever an argument. SMOKE_CLIENT_ID and SMOKE_CLIENT_SECRET (an app of the product commentary-free) add one real line
# to the smoke test; without them it only shows that the health check answers and that callers without a key are refused.
#
# commentary-mcp-v1 needs Apigee runtime 1-18-0-apigee-8 or later, a Comprehensive environment and API hub. The smoke test then calls
# the tool as an agent would, so the app needs the product commentary-mcp too. That product exists only after a first deployment with
# --products: do that one without the two variables, add the product to the app, and deploy again with them.
#
# The debug mask (gateway/debugmask.json) goes first and stays after a failure: it only hides more. It needs the permission
# apigee.maskconfigs.update.
set -euo pipefail

usage() { sed -n '2,/^set /{/^set /!p;}' "$0" | sed 's/^# \{0,1\}//'; }
fail() { printf 'deploy.sh: %s\n' "$*" >&2; exit 2; }

ORG='' TARGET_ENV='' HOST='' RUNTIME_SA='' DRY_RUN='' PRODUCTS='' WITHOUT=()
while [ $# -gt 0 ]; do
  case "$1" in
    --org) ORG="${2:?}"; shift 2 ;;
    --env) TARGET_ENV="${2:?}"; shift 2 ;;
    --host) HOST="${2:?}"; shift 2 ;;
    --runtime-sa) RUNTIME_SA="${2:?}"; shift 2 ;;
    --without) WITHOUT+=(--without "${2:?}"); shift 2 ;;
    --products) PRODUCTS=1; shift ;;
    --free-trial) WITHOUT+=(--free-trial); shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) fail "unknown argument $1, see --help" ;;
  esac
done
[ -n "$ORG" ] && [ -n "$TARGET_ENV" ] && [ -n "$HOST" ] && [ -n "$RUNTIME_SA" ] || fail 'needs --org, --env, --host and --runtime-sa, see --help'
case "$HOST" in */* | *:*) fail '--host is a host name only, such as api.example.com' ;; esac

PYTHON="${PYTHON:-python3}"
RETRIES="${SMOKE_RETRIES:-12}" PAUSE="${SMOKE_PAUSE:-10}" # a new route can take a minute or two to reach every gateway node
GATEWAY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$GATEWAY/tools/build.py"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/products"

if [ -z "$DRY_RUN" ]; then
  for tool in apigeecli gcloud curl; do command -v "$tool" >/dev/null || fail "$tool is not installed"; done
fi

run() {
  printf '+ %s\n' "$*"
  [ -n "$DRY_RUN" ] || "$@"
}

# apigeecli waits for as long as Apigee says "in progress", so the limit has to come from outside. The MCP proxy takes minutes.
CLI=(timeout 900 apigeecli)
COMMON=(--org "$ORG" --env "$TARGET_ENV" --default-token --disable-check)

# --- what is deployed now ------------------------------------------------------------------------------------------------------

snapshot() { # NAME: writes NAME-apis.json and NAME-sharedflows.json
  local kind
  for kind in apis sharedflows; do
    printf '+ %s\n' "${CLI[*]} $kind listdeploy ${COMMON[*]} --print-output=false"
    if [ -n "$DRY_RUN" ]; then
      echo '{}' >"$WORK/$1-$kind.json"
    else
      "${CLI[@]}" "$kind" listdeploy "${COMMON[@]}" --print-output=false >"$WORK/$1-$kind.json" || return 1
    fi
  done
}

revision() { # FILE PROXY: the deployed revision, or nothing. While two overlap, the newer one counts.
  "$PYTHON" -c '
import json, sys
found = [int(d["revision"]) for d in json.load(open(sys.argv[1])).get("deployments", []) if d["apiProxy"] == sys.argv[2]]
print(max(found, default=""))' "$1" "$2" | tr -d '\r'
}

# --- the Apigee API, for what apigeecli cannot do --------------------------------------------------------------------------------

api() { # METHOD PATH ANSWER_FILE [BODY_FILE]: prints the HTTP status
  local token
  token="$(gcloud auth application-default print-access-token | tr -d '\r')" || return 1
  curl -sS --max-time 60 -o "$3" -w '%{http_code}' -X "$1" -H 'Content-Type: application/json' ${4:+--data-binary "@$4"} \
    --config - "https://apigee.googleapis.com/v1/organizations/$ORG/$2" <<<"header = \"Authorization: Bearer $token\""
}

# Without it a debug session shows everybody who may open one the callers' tokens, the services' API keys and the messages.
hide_secrets() {
  local status missing
  printf '+ set the debug mask of the environment %s\n' "$TARGET_ENV"
  [ -z "$DRY_RUN" ] || return 0
  # Only the list of variables, and as a whole: by default Apigee would add to the old list and never drop a name.
  status="$(api PATCH "environments/$TARGET_ENV/debugmask?updateMask=variables&replaceRepeatedFields=true" "$WORK/answer.json" "$GATEWAY/debugmask.json")" || return 1
  if [ "$status" != 200 ]; then
    printf 'debug mask: HTTP %s\n' "$status" >&2
    cat "$WORK/answer.json" >&2
    return 1
  fi
  missing="$("$PYTHON" -c '
import json, sys
want, have = (set(json.load(open(path))["variables"]) for path in sys.argv[1:])
print(*sorted(want - have))' "$GATEWAY/debugmask.json" "$WORK/answer.json" | tr -d '\r')" || return 1
  [ -z "$missing" ] || { printf 'debug mask: Apigee did not take %s\n' "$missing" >&2; return 1; }
}

# Products do not go through apigeecli: 2.17 drops fields it does not know without a word, among them payloadOperationGroup, and the
# product would then be made without its operations.
send_products() {
  local file name status
  if [ -z "$PRODUCTS" ]; then
    echo 'API products: left as they are (--products changes them, for every environment)'
    return 0
  fi
  for file in "$WORK"/bundles/products/*.json; do
    [ -e "$file" ] || continue
    name="$(basename "$file" .json)"
    printf '+ create or update the API product %s\n' "$name"
    [ -z "$DRY_RUN" ] || continue
    status="$(api GET "apiproducts/$name" "$WORK/answer.json")" || return 1
    case "$status" in
      200)
        cp "$WORK/answer.json" "$WORK/products/$name.json"
        status="$(api PUT "apiproducts/$name" "$WORK/answer.json" "$file")" || return 1
        ;;
      404) status="$(api POST apiproducts "$WORK/answer.json" "$file")" || return 1 ;;
    esac
    case "$status" in
      200 | 201) ;;
      *) printf 'API product %s: HTTP %s\n' "$name" "$status" >&2; cat "$WORK/answer.json" >&2; return 1 ;;
    esac
  done
}

# --- the smoke test ------------------------------------------------------------------------------------------------------------

expect() { # STATUS TEXT_IN_THE_ANSWER PATH [CURL ARGUMENTS]
  local want="$1" text="$2" path="$3" status='' try
  shift 3
  printf '+ expect HTTP %s and %s from https://%s%s\n' "$want" "$text" "$HOST" "$path"
  [ -z "$DRY_RUN" ] || return 0
  for ((try = 1; try <= RETRIES; try++)); do
    status="$(curl -sS --max-time 120 -D "$WORK/headers.txt" -o "$WORK/answer.json" -w '%{http_code}' "$@" "https://$HOST$path")" || true
    if [ "$status" = "$want" ] && grep -Eqi -- "$text" "$WORK/headers.txt" "$WORK/answer.json"; then return 0; fi
    [ "$try" = "$RETRIES" ] || sleep "$PAUSE"
  done
  printf 'smoke test: %s answered HTTP %s after %s tries\n' "$path" "$status" "$RETRIES" >&2
  return 1
}

LINE='{"match_context":{"batting_team":"Team A","bowling_team":"Team B","over":"12.3","score":"98/3"},"delivery":{"line":"outside off","length":"full","shot":"cover drive","outcome":"4"}}'

smoke_test() {
  local json=(-H 'Content-Type: application/json') token
  expect 200 '"status"' /commentary/v1/health || return 1
  expect 404 not_found /commentary/v1/no-such-path || return 1
  expect 401 invalid_client /oauth/v1/token -d grant_type=client_credentials || return 1
  expect 401 invalid_token /commentary/v1/lines "${json[@]}" -d "$LINE" || return 1
  expect 401 invalid_api_key /llm/v1/chat/completions "${json[@]}" -d '{"model":"cricket-commentary","messages":[]}' || return 1
  if [ -e "$WORK/bundles/proxies/commentary-mcp-v1.zip" ]; then
    # Google sets up its side after the deployment, and the path answers 404 for some minutes: wait longer than for the others.
    RETRIES=$((RETRIES * 3)) expect 401 invalid_token /mcp/commentary/v1 "${json[@]}" -H 'Accept: application/json, text/event-stream' \
      -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' || return 1
  fi
  if [ -z "${SMOKE_CLIENT_ID:-}" ] || [ -z "${SMOKE_CLIENT_SECRET:-}" ]; then
    echo 'SMOKE_CLIENT_ID and SMOKE_CLIENT_SECRET are not set: no real line was asked for'
    return 0
  fi
  echo '+ get a token and ask for one line'
  [ -z "$DRY_RUN" ] || return 0
  printf 'user = "%s:%s"\n' "$SMOKE_CLIENT_ID" "$SMOKE_CLIENT_SECRET" >"$WORK/client"
  expect 200 access_token /oauth/v1/token --config "$WORK/client" -d grant_type=client_credentials || return 1
  token="$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["access_token"])' "$WORK/answer.json" | tr -d '\r')" || return 1
  printf 'header = "Authorization: Bearer %s"\n' "$token" >"$WORK/client"
  # pass, retry or fallback: a model answered. backend_error means llm-v1 or both models behind it did not.
  expect 200 '^x-guardrail: *(pass|retry|fallback)' /commentary/v1/lines --config "$WORK/client" "${json[@]}" -d "$LINE" || return 1
  if [ -e "$WORK/bundles/proxies/commentary-mcp-v1.zip" ]; then
    # The 401 above came from our proxy. Only a real call shows that Google's MCP server behind it is ready.
    echo '+ call the tool create_commentary_line as an agent would'
    GATEWAY_BASE_URL="https://$HOST" GATEWAY_CLIENT_ID="$SMOKE_CLIENT_ID" GATEWAY_CLIENT_SECRET="$SMOKE_CLIENT_SECRET" \
      "$PYTHON" "$GATEWAY/tests/mcp_client.py" --wait 300 || return 1
  fi
}

# --- there and back ------------------------------------------------------------------------------------------------------------

deploy() {
  local zip name
  for zip in "$WORK"/bundles/sharedflows/*.zip; do
    name="$(basename "$zip" .zip)"
    run "${CLI[@]}" sharedflows create bundle --name "$name" --sf-zip "$zip" --sa "$RUNTIME_SA" --ovr --wait "${COMMON[@]}" || return 1
  done
  for zip in "$WORK"/bundles/proxies/*.zip; do
    name="$(basename "$zip" .zip)"
    run "${CLI[@]}" apis create bundle --name "$name" --proxy-zip "$zip" --sa "$RUNTIME_SA" --ovr --wait "${COMMON[@]}" || return 1
  done
  send_products && smoke_test
}

go_back() { # carries on after an error: one thing that cannot be put back must not keep the rest from it
  local kind folder zip name before now file status failed=0 extra
  snapshot now || { echo 'cannot see what is deployed' >&2; return 1; }
  for kind in apis sharedflows; do # proxies first: a shared flow that is in use cannot be taken away
    # no conflict report: this revision was running a few minutes ago
    if [ "$kind" = apis ]; then folder=proxies extra=(--safedeploy=false); else folder=sharedflows extra=(); fi
    for zip in "$WORK/bundles/$folder"/*.zip; do
      name="$(basename "$zip" .zip)"
      before="$(revision "$WORK/before-$kind.json" "$name")" && now="$(revision "$WORK/now-$kind.json" "$name")" || { failed=1; continue; }
      if [ "$before" = "$now" ]; then
        continue
      elif [ -n "$before" ]; then
        run "${CLI[@]}" "$kind" deploy --name "$name" --rev "$before" --sa "$RUNTIME_SA" --ovr --wait ${extra[@]+"${extra[@]}"} "${COMMON[@]}" || failed=1
      else
        run "${CLI[@]}" "$kind" undeploy --name "$name" --rev "$now" "${COMMON[@]}" || failed=1
      fi
    done
  done
  for file in "$WORK"/products/*.json; do
    [ -e "$file" ] || continue
    name="$(basename "$file" .json)"
    printf '+ put the API product %s back\n' "$name"
    status="$(api PUT "apiproducts/$name" "$WORK/answer.json" "$file")" && [ "$status" = 200 ] || failed=1
  done
  return "$failed"
}

"$PYTHON" "$BUILD" check || fail 'the bundles have faults, nothing was sent'
"$PYTHON" "$BUILD" bundle --out "$WORK/bundles" --server "https://$HOST" ${WITHOUT[@]+"${WITHOUT[@]}"}
snapshot before || fail 'cannot see what is deployed, nothing was changed'
hide_secrets || fail 'the debug mask is not set, so nothing was deployed'

if deploy; then
  if [ -n "$DRY_RUN" ]; then echo 'Dry run: nothing was sent.'; else echo "Deployed to $TARGET_ENV and tested."; fi
  exit 0
fi
echo 'Something failed: going back to what was deployed before.' >&2
if go_back; then
  echo 'The earlier revisions are back. New API products, if any, stay: no app uses them yet.' >&2
else
  echo 'NOT everything could be put back. Look at the deployments in the Apigee console now.' >&2
fi
exit 1
