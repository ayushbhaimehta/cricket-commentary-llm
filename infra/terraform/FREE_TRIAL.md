# Cricket commentary · two-model Apigee demo

Use the **local run** for a demo without a cloud account, payment method or Google Cloud usage. It exercises the real Apigee policies in Google's emulator, FastAPI, llama.cpp and both Qwen models. The optional cloud steps below are a runbook for a future evaluation. They have only been checked locally.

## Run on this laptop

Start Docker Desktop in Linux container mode. In PowerShell, from the existing checkout, run

```powershell
Set-Location C:\dev\cricket-commentary-llm
.\.venv\Scripts\python.exe -u gateway\tests\local_trial.py --mcp
```

The optional `--mcp` check uses the Python MCP SDK installed in the project environment. On a fresh machine install the project with `python -m pip install -e ".[dev,mcp]"`. Omit `--mcp` to run just the REST demo.

The runner needs a free test emulator, Docker images `gcr.io/apigee-release/hybrid/apigee-emulator:2.0.4` and `ghcr.io/ggml-org/llama.cpp:server-b12808`, Git for Windows with OpenSSL, the project's Python environment, and the following files already on this laptop.

- `models/cricket-commentary-qwen3-4b-v2-Q4_K_M.gguf` is the fine-tuned primary.
- `models/qwen3-4b-instruct-2507-base-Q4_K_M.gguf` is the base model used for failover.
- `data/processed/events_test.jsonl` supplies held-out cricket events. Keep this file and both models outside Git.

Allow about 6 GiB of Docker memory. Only one model is loaded at a time. The script uses loopback ports 8080, 8998 and 18081–18084. It creates temporary credentials, starts the API and emulator, and removes its containers on exit. If an earlier test emulator is present, finish that test and run `.\.venv\Scripts\python.exe gateway\tests\emulator.py stop` before the demo. A new emulator prevents stale model settings.

### What to show

Open `gateway/tests/local_trial.json` after the run. An empty `failures` list and exit code 0 indicate success. The recorded run on 30 December 2026 took a few minutes.

| Step | Evidence from the local run |
|---|---|
| Sign-in | The wrong client secret and 20 calls without an access token returned 401. |
| Normal commentary | Fine-tuned Qwen wrote 12 of 12 lines. The median response time was 2.71 seconds across the whole path. |
| Five requests per hour | Five passed. All 10 further calls returned 429 with a retry time. |
| 1,000 model tokens per hour | Seven passed. All 10 further calls returned 429 with a retry time. |
| Primary unavailable | Base Qwen produced three lines. The internal route was `backup-failover` and each response recorded token usage. |
| Recovery | After the primary restarted and the 30-second pause expired, the next line used `own`. |
| Local MCP | The Python SDK negotiated `2025-11-25` over stdio, listed `create_commentary_line` and called it with one repeated delivery. The fine-tuned primary's line passed the outcome check. |

The application checks runs, boundaries and wickets. A template can also pass that check, so look at `model` and `guardrail` as well. All 16 responses in the normal, failover and recovery checks came from models. The three failover balls, recovery ball and additional MCP call reuse events from the first 12. This small sample demonstrates routing. It cannot establish overall model accuracy or uninterrupted availability. The token limit takes effect after the call that crosses it because final usage arrives with the response.

For controlled timeout and quota tests with stand-ins, run this separately with the demo stopped.

```powershell
.\.venv\Scripts\python.exe -m pytest gateway\tests\test_own_backup.py --backup=own --emulator=start -q
```

## Rehearse the deployment locally

No login is needed. The first build and Terraform initialization download tools and pinned providers. Only the repository is mounted read-only. The separate Docker volume caches the providers.

```powershell
docker build -t gateway-toolbox infra/toolbox
docker run --rm -v "${PWD}:/repo:ro" -v cricket-tf-tools:/terraform-data gateway-toolbox bash /repo/infra/toolbox/preflight.sh
```

The preflight checks for both model files and test events, validates and packs the proxies, prints a deployment dry run and runs Terraform with mock providers. A normal deployment has a Gemini target. **The two-Qwen profile requires both `backup_model = "own"` in Terraform and `--free-trial` when packaging products.** The profile also disables the Vertex target, API and runtime role. The trial bundles omit Gemini from the model list and add two small demo quotas.

**Stop here for a no-cloud demo.** You already have a repeatable recording path and a results file.

## Optional weekend on Google Cloud

### Before starting

Google requires [active billing even for an Apigee evaluation](https://docs.cloud.google.com/apigee/docs/api-platform/get-started/prerequisites). A [Google Cloud Free Trial](https://docs.cloud.google.com/free/docs/free-cloud-features) and an [Apigee evaluation](https://docs.cloud.google.com/apigee/docs/api-platform/get-started/compare-paid-eval) are separate. Google lists 90 days or credit exhaustion for the former and 60 days for the latter. Access and quotas depend on the account. A free Apigee evaluation does not make the load balancer, Cloud Run, storage, registry and logging free.

- For a zero-spend constraint, proceed only if the console confirms an active **Free Trial** billing account, sufficient credit and service access. If Google asks for a paid upgrade, stop. A budget alert alone [does not cap spending](https://docs.cloud.google.com/billing/docs/how-to/budgets).
- Use a new, disposable project with no other workloads. Confirm that you have permission to upload both model weights, the API image and the individual test events. This setup uses the project owner for the manual deployment. Keep the project's ID and billing details private.
- Allow time for provisioning and certificates. Stop on any failed command. Never substitute a paid organization or enable Vertex to work around an evaluation limit.
- `prod` below is a label inside this disposable project. The API calls that environment. Never point the failover test at a live service.

### Sign in and check access

From the repository root in PowerShell, use the dedicated Docker volume for [Google CLI login](https://docs.cloud.google.com/sdk/gcloud/reference/auth/login). The Google image declares a separate mount for `/root/.config`. Mounting only `/root` loses the login when the temporary container exits. Complete sign-in privately. Enter the code only in the Google CLI prompt. Skip the first command if you have already signed in with this mount.

```powershell
docker run --rm -it -v cricket-trial-gcloud:/root/.config gateway-toolbox gcloud auth login --no-launch-browser --update-adc
docker run --rm -v "${PWD}/infra/toolbox:/tools:ro" -v cricket-trial-private:/root -v cricket-trial-gcloud:/root/.config gateway-toolbox python3 /tools/trial_project.py
```

The second command is read-only on Google Cloud. It checks the login and reports the number of open accounts. An open account alone does not establish trial status. Confirm the trial banner, expiry, and remaining credits in [Cloud Billing](https://console.cloud.google.com/billing). Google limits which trials can use credit for Gemini on Vertex AI. The two-Qwen configuration makes no Gemini calls.

### Create the empty project

Run this only for a new disposable project. The command reserves an ID in the private volume and requests project creation without linking billing, enabling Cloud APIs or uploading files. Repeated calls inspect the same project. If creation is interrupted, check the reserved ID before taking any action.

```powershell
docker run --rm -v "${PWD}/infra/toolbox:/tools:ro" -v cricket-trial-private:/root -v cricket-trial-gcloud:/root/.config gateway-toolbox python3 /tools/trial_project.py --create
```

If Google rejects creation because of the project limit, stop. The [project quota form](https://support.google.com/code/contact/project_quota_increase) is a separate request. The script preserves that rejection locally so you can run `--create` again once capacity is available. A timeout leaves the original ID reserved to avoid creating duplicates.

Only after checking the specific Free Trial account, use [Cloud Billing](https://console.cloud.google.com/billing) to link it to this project. Stop if the only option is paid. Re-run the read-only check to confirm the link. Neither script can upgrade a trial.

### Provision only after confirming eligibility

Keep the terminal open. The next steps can consume credits. Use the same private volumes, with a separate one for provider downloads.

```powershell
docker run --rm -it --name cricket-trial-tools -v "${PWD}:/repo:ro" -v cricket-tf-tools:/terraform-data -v cricket-trial-private:/root -v cricket-trial-gcloud:/root/.config gateway-toolbox bash
```

Inside the toolbox, check the recorded project and billing before enabling services.

```bash
umask 077
TF_VAR_project_id=$(cat /root/trial-project-id) || exit 1
export TF_VAR_project_id
test "$(gcloud billing projects describe "$TF_VAR_project_id" --format='value(billingEnabled)')" = True || exit 1
gcloud config set project "$TF_VAR_project_id"
gcloud services enable cloudresourcemanager.googleapis.com serviceusage.googleapis.com iam.googleapis.com
gcloud auth application-default set-quota-project "$TF_VAR_project_id"
mkdir /root/trial
cp /repo/infra/terraform/*.tf /repo/infra/terraform/.terraform.lock.hcl /root/trial/
cp /repo/infra/terraform/trial.tfvars.example /root/trial/terraform.tfvars
cd /root/trial
terraform init -input=false -lockfile=readonly
terraform validate
terraform apply -target=google_apigee_organization.org
```

Review each plan before accepting. Confirm `billing_type = "EVALUATION"`. This first stage checks eligibility before uploading files. On refusal, skip to cleanup. If provisioning creates environments automatically, inspect them in Apigee. The evaluation permits two. Resolve any conflict with Terraform's `test` and `prod` names before the full apply. Do not delete an environment with traffic or unrelated assets.

If reopening the toolbox, use the same volume, set `TF_VAR_project_id` again and run `cd /root/trial`. Keep the existing state. For an optional email budget, set `TF_VAR_billing_account_id` and `TF_VAR_monthly_budget` before applying. The budget requires billing permissions and uses your billing currency.

```bash
terraform apply -target=google_artifact_registry_repository.images \
  -target=google_storage_bucket.models -target=google_secret_manager_secret.llm_api_key
terraform output -raw image_repository
```

In a **second PowerShell window** at the repository root, build the API locally. This sends the resulting image to your registry using a short-lived [registry login](https://docs.cloud.google.com/artifact-registry/docs/docker/authentication). Use a separate Docker configuration and sign out afterwards. Do not print the access token.

```powershell
$repo = docker exec -w /root/trial cricket-trial-tools terraform output -raw image_repository
if ($LASTEXITCODE -ne 0 -or $repo -notmatch '^us-central1-docker\.pkg\.dev/[a-z0-9-]+/commentary$') { throw 'Check the registry output' }
$registry = $repo.Split('/')[0]
$cfg = (New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))).FullName
docker build -t "$repo/commentary-api:v1" .
if ($LASTEXITCODE -ne 0) { throw 'Image build failed' }
docker exec cricket-trial-tools gcloud auth print-access-token | docker --config $cfg login -u oauth2accesstoken --password-stdin "https://$registry"
if ($LASTEXITCODE -ne 0) { throw 'Registry login failed' }
try {
    docker --config $cfg push "$repo/commentary-api:v1"
    if ($LASTEXITCODE -ne 0) { throw 'Image push failed' }
} finally {
    docker --config $cfg logout $registry
}
```

Back in the toolbox, upload just the two weight files. Add the placeholder secret **once** for first startup. The real value will be generated after deploying the products.

```bash
bucket=$(terraform output -raw model_bucket)
gcloud storage cp /repo/models/cricket-commentary-qwen3-4b-v2-Q4_K_M.gguf \
  /repo/models/qwen3-4b-instruct-2507-base-Q4_K_M.gguf "$bucket/"
printf '%s' not-set-yet | gcloud secrets versions add commentary-llm-api-key --data-file=-
terraform plan
terraform apply
terraform output apigee_environment_types
gcloud compute ssl-certificates list --format='table(name,managed.status)'
```

Check that the plan contains two CPU model services, minimum zero and maximum one instance each, plus the API. There should be no Vertex role, GPU, GitHub federation or API hub. If the evaluation refuses the requested environment type, check the platform README before retrying. Wait for the certificate to become `ACTIVE`. A shared nip.io domain may encounter issuance limits. Keep TLS verification on.

### Sunday · deploy, test and record

In the toolbox, load signing keys once for this environment. The manual path skips MCP because the managed MCP server needs separate prerequisites. Deploying products changes their settings across the organization.

```bash
org="$TF_VAR_project_id"
host=$(terraform output -json gateway_urls | python3 -c 'import json,sys; print(json.load(sys.stdin)["prod"].removeprefix("https://"))')
sa=$(terraform output -raw apigee_runtime_service_account)
bash /repo/infra/terraform/load-jwt-keys.sh "$org" prod
bash /repo/gateway/tools/deploy.sh --org "$org" --env prod --host "$host" --runtime-sa "$sa" \
  --products --free-trial --without commentary-mcp-v1
python3 /repo/gateway/tools/make_apps.py --org "$org" --env prod --env-group-host "$host" \
  --llm-secret commentary-llm-api-key --out /root/gateway-apps.env
```

Keep the key file in the private volume. A running API instance may have the placeholder value. Allow idle instances to stop, then check that the API reports `ok`. Do not accept template-only results as proof. If the token policies cannot deploy on this evaluation, record the limitation and use the emulator results.

```bash
curl -fsS "https://$host/commentary/v1/health"
```

Run **one** of the following checks per fresh hourly allowance. A normal check sends test events through both gateways and tests sign-in and both limits.

```bash
python3 /repo/gateway/tests/cloud_check.py --keys /root/gateway-apps.env --out /root/cloud_results.json
```

For the full demonstration instead, the following command temporarily redirects `own-llm` to an invalid host for the whole demo environment. It checks the project, host and backup setup first. It restores the target in a `finally` block and waits for the primary route. Keep the session open. If interrupted, review `terraform plan` and apply the restoration before sending more calls. Do not run this during any other use of the gateway.

```bash
python3 /repo/gateway/tests/cloud_check.py --keys /root/gateway-apps.env --out /root/cloud_results.json \
  --failover --org "$org" --env prod
```

Check the exit status, `failures`, the models on each row, and the HTTP 429 counts. A command that aborts may leave a prior report in place. Verify the file is from this run. Record a successful run without showing credentials. From PowerShell, copy only the results while the toolbox is running.

```powershell
docker cp cricket-trial-tools:/root/cloud_results.json .\gateway\tests\cloud_results.json
```

### Optional managed MCP check

The local tool uses the Python SDK and stdio. Google's [managed MCP proxy](https://docs.cloud.google.com/apigee/docs/api-platform/apigee-mcp/apigee-mcp-quickstart) needs an eligible Apigee evaluation, API hub, a Comprehensive environment and a supported runtime. Leave API hub disabled until you verify eligibility and the impact on credits. Stop on any request to upgrade.

If approved for the evaluation, set `enable_api_hub = true` in the private Terraform variables, review the plan, provision it and check that Apigee is attached. From the toolbox session with the same `org`, `host` and `sa` variables, include the managed proxy and create a separate agent key. Keep this key file in the private volume.

```bash
bash /repo/gateway/tools/deploy.sh --org "$org" --env prod --host "$host" --runtime-sa "$sa" --products --free-trial
python3 /repo/gateway/tools/make_apps.py --org "$org" --env prod --env-group-host "$host" --mcp --out /root/gateway-apps.env
python3 /repo/gateway/tests/mcp_client.py --keys /root/gateway-apps.env --wait 300
python3 /repo/gateway/tests/mcp_client.py --keys /root/gateway-apps.env --stateless --wait 300
```

Each check requires an unauthorized request to return 401 before it signs in and calls the tool. Record live status separately from the emulator results. If either protocol is unsupported, record which one failed.

### Clean up the same weekend

1. Verify the project ID in the console and confirm it contains only this demo. Save the results before shutting down resources.
2. In Cloud Billing, [disable billing](https://docs.cloud.google.com/billing/docs/how-to/modify-project) for that dedicated project and shut down the project in Manage Resources. Check that the project is pending deletion. Remove any demo budget from the billing account. Confirm that no separate resources remain active. Apigee expiry alone does not clean up the other services.
3. Once cleanup is confirmed, exit the toolbox. If you no longer need the sign-in, keys or state, remove only the two dedicated volumes with `docker volume rm cricket-trial-gcloud cricket-trial-private`. Keep them until cleanup is complete.

The manual path does not demonstrate a GitHub Actions deployment. If using the separate workflow later, select `free_trial` together with product updates, follow the identity setup in `infra/terraform/README.md`, and keep the two-Qwen Terraform profile. Verify managed MCP independently before claiming it worked in the cloud.
