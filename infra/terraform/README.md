# The platform on Google Cloud

**For a no-charge demonstration, start with the [local two-Qwen demo](FREE_TRIAL.md).** It needs no Google account.
The optional evaluation profile uses a second CPU service for base Qwen and disables the Vertex target.
The standard configuration below defaults to Gemini, and cloud resources can incur costs.

Terraform makes everything the gateway stands on: an Apigee X evaluation organisation (`test` and `prod`), the load balancer in
front of it, two Cloud Run services, accounts, storage and a budget. The workflow `gateway-deploy` puts the proxies on it.

## What it costs

Read this before the first command. Prices are for us-central1 in December 2026; "about" marks an estimate.

| | USD |
|---|---|
| Every hour, even if nobody calls | 0.025 (load balancer) |
| 60 days, nobody calls | 36, and under 1 for the model file and images |
| 1,000 lines by our own model | about 2, at 8 seconds a line; Cloud Run's free allowance covers about the first 2,800 a month |
| 1,000 lines by Gemini, the backup | about 0.15 |
| Ceiling, if somebody keeps everything busy for a month | model 557, API 66, Gemini about 4 a day (token quota of `llm-internal`) |
| Options: `llm_min_instances = 1`, `llm_gpu_enabled = true` | 105 a month; 1 for each hour an instance is up |
| Apigee | free for 60 days, then deleted; a paid environment of this kind costs 1,460 to 3,431 a month |

**The budget only sends e-mails. It does not stop anything.** Prices: [Apigee](https://cloud.google.com/apigee/pricing),
[load balancer](https://cloud.google.com/load-balancing/pricing), [Cloud Run](https://cloud.google.com/run/pricing),
[Gemini](https://cloud.google.com/vertex-ai/generative-ai/pricing), [storage](https://cloud.google.com/storage/pricing).

**On day 60 Google deletes the Apigee organisation, but not the load balancer**, which goes on costing 18 USD a month until you take
it down. Put day 55 in your calendar.

## Steps

Allow half a day, most of it waiting. Work on the PC that has the model file, which is not in git, with Terraform 1.17, gcloud,
Docker, openssl and Python, in bash (on Windows: Git Bash, after `export PYTHON=python`). Run the commands in this folder.

1. **By hand:** accept Google's terms, create a project used for nothing else, link a billing account. You need the Owner role,
   and Billing Account Costs Manager for the budget. Copy `terraform.tfvars.example` to `terraform.tfvars` and fill it in.
   ```bash
   gcloud auth login && gcloud auth application-default login && gcloud config set project example-project
   gcloud services enable cloudresourcemanager.googleapis.com serviceusage.googleapis.com iam.googleapis.com
   terraform init
   ```
2. **What Cloud Run needs before it can start** (the only time `-target` is right):
   ```bash
   terraform apply -target=google_artifact_registry_repository.images -target=google_storage_bucket.models \
     -target=google_secret_manager_secret.llm_api_key
   ```
3. **Fill those three.** The key is a stand-in until step 7.
   ```bash
   REPO=$(terraform output -raw image_repository) && gcloud auth configure-docker "${REPO%%/*}"
   docker build -t "$REPO/commentary-api:v1" ../.. && docker push "$REPO/commentary-api:v1"
   gcloud storage cp ../../models/cricket-commentary-qwen3-4b-Q4_K_M.gguf "$(terraform output -raw model_bucket)"
   printf not-set-yet | gcloud secrets versions add commentary-llm-api-key --data-file=-
   ```
4. **The rest:** set `github_repository_id`, then `terraform apply`. The organisation and its instance take up to 45 minutes. It may
   have two environments only, and Apigee sometimes makes its own: if `test` or `prod` is refused, find the others with
   `gcloud apigee environments list`, undeploy and delete them in the console, and apply again.
5. **Signing keys**, not in Terraform because its state would show them: `bash load-jwt-keys.sh example-project test`, then `prod`.
   With your own host names, point their A records to the output `gateway_ip`. Then wait, up to an hour, until this says ACTIVE:
   `gcloud compute ssl-certificates list --format="table(name,managed.status)"`.
6. **GitHub:** the workflow must be on the default branch, `main`. Create the environments `test` and `prod`, for the branch `main`
   only, with the variables listed at the top of `gateway-deploy.yml`, and with required reviewers. GitHub's Free, Pro and Team
   plans have reviewers for public repositories only: without them, anyone who can push to `main` can deploy. Run the workflow for
   `test` **with the option products** (the first deployment needs it), then for `prod`.
7. **The API's own key:** in the Apigee console, create a developer and an app with the product `llm-internal`, and **approve** the
   product in the app: until then the key is refused. Store the key with
   `gcloud secrets versions add commentary-llm-api-key --data-file=-`. New instances read it, old ones stop when idle. Until all
   this is done, every line is a template line.
8. **Try `llm-v1` in `test` directly**, because the API only ever calls the one in `prod`. Look for `x-llm-route: own`; the first
   answer may say `vertex-failover`, because the model is still loading.
   ```bash
   curl -si https://TEST_HOST/llm/v1/chat/completions -H 'Content-Type: application/json' \
     -H "Authorization: Bearer $(gcloud secrets versions access latest --secret=commentary-llm-api-key)" \
     -d '{"model":"cricket-commentary","messages":[{"role":"user","content":"Four through the covers."}],"max_tokens":40}'
   ```
9. **After the first real lines, see who wrote them.** Many `vertex-failover` while the model is running mean that 8 CPUs are too
   slow for the 15 seconds `llm-v1` waits.
   ```bash
   gcloud logging read 'logName:"apigee-gateway" AND jsonPayload.proxy="llm-v1"' --format='value(jsonPayload.route)' | sort | uniq -c
   ```

After a new image: a new tag in `commentary_api_tag`, then `terraform apply`. `commentary-mcp-v1` needs `enable_api_hub = true`.

## Taking it down

Delete the project; that stops everything in it. The budget belongs to the billing account: delete it in the console.

```bash
gcloud billing projects unlink example-project && gcloud projects delete example-project
```

To keep the project: undeploy all proxies and shared flows, then `terraform destroy`. After day 60, first run `terraform state rm` for
every `google_apigee_*` line of `terraform state list`. A new start in the same project has to wait: the names of the GitHub
identity pool and the custom role stay taken for 30 days or more.

## Not tested

None of this has run against Google Cloud. Google documents environment types for pay-as-you-go only: if it refuses
`COMPREHENSIVE`, set `apigee_environment_type = null` and look at the output `apigee_environment_types`.
