#!/usr/bin/env bash
# Run inside gateway-toolbox with the repository mounted read-only at /repo.
# No Google account, API calls or uploads. Terraform may download the locked providers on first use.
set -euo pipefail
umask 077
cd /repo
for tool in openssl curl timeout python3 gcloud apigeecli terraform; do
  command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
apigeecli --version
terraform version
python3 gateway/tests/cloud_check.py --help >/dev/null
python3 gateway/tools/make_apps.py --help >/dev/null
python3 infra/toolbox/trial_project.py --help >/dev/null
python3 gateway/tests/mcp_client.py --help >/dev/null
python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "gateway/tests")
from cloud_check import pick_events
from local_trial import MODEL, BACKUP
events = pick_events(30)
settings = Path("infra/terraform/trial.tfvars.example").read_text()
for file in (MODEL, BACKUP):
    path = Path("models") / file
    if not path.is_file() or path.stat().st_size < 1_000_000_000 or file not in settings:
        raise SystemExit(f"Missing or unexpected model file: {file}")
    with path.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise SystemExit(f"Not a GGUF file: {file}")
print("Both GGUF files and the test events are present.")
PY
bash -n infra/terraform/load-jwt-keys.sh
bash gateway/tools/deploy.sh --org example-project --env prod --host api.example.com \
  --runtime-sa apigee-runtime@example-project.iam.gserviceaccount.com \
  --without commentary-mcp-v1 --products --free-trial --dry-run

# Also check the optional managed MCP package, without contacting Google.
bash gateway/tools/deploy.sh --org example-project --env prod --host api.example.com \
  --runtime-sa apigee-runtime@example-project.iam.gserviceaccount.com \
  --products --free-trial --dry-run

# No existing state or terraform.tfvars from a working deployment.
project="$(mktemp -d)"
trap 'rm -rf "$project"' EXIT
cp infra/terraform/*.tf infra/terraform/.terraform.lock.hcl "$project/"
cp -r infra/terraform/tests "$project/"
terraform fmt -check -diff - < infra/terraform/trial.tfvars.example
cd "$project"
terraform fmt -check -recursive -diff
if [ ! -d "$TF_DATA_DIR/providers" ]; then
  terraform init -backend=false -input=false -lockfile=readonly
fi
terraform validate
terraform test -no-color
echo "Local checks passed. No Google resources created."
