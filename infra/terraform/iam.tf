# One account per job, each with only what that job needs. No keys are made for any of them.

resource "google_service_account" "apigee_runtime" {
  account_id   = "apigee-runtime"
  display_name = "Apigee proxies"
  description  = "Calls the Cloud Run services and Vertex AI, writes the gateway log"

  depends_on = [google_project_service.enabled]
}

resource "google_service_account" "commentary_api" {
  account_id   = "commentary-api"
  display_name = "Commentary API"

  depends_on = [google_project_service.enabled]
}

resource "google_service_account" "commentary_llm" {
  account_id   = "commentary-llm"
  display_name = "Commentary model server"

  depends_on = [google_project_service.enabled]
}

resource "google_service_account" "gateway_deployer" {
  account_id   = "gateway-deployer"
  display_name = "Gateway deployer (CI)"

  depends_on = [google_project_service.enabled]
}

# --- apigee-runtime ---

# A binding, not a member: it is the whole list of invokers, so anyone added by hand is removed at the next apply.
resource "google_cloud_run_v2_service_iam_binding" "only_apigee_invokes" {
  for_each = merge(
    { commentary-api = google_cloud_run_v2_service.commentary_api.name },
    { for name, service in google_cloud_run_v2_service.commentary_llm : name => service.name },
  )

  location = var.region
  name     = each.value
  role     = "roles/run.invoker"
  members  = [google_service_account.apigee_runtime.member]
}

resource "google_project_iam_member" "apigee_runtime" {
  for_each = toset(concat(["roles/logging.logWriter"], var.backup_model == "gemini" ? ["roles/aiplatform.user"] : []))

  project = var.project_id
  role    = each.value
  member  = google_service_account.apigee_runtime.member
}

# Apigee's own service agent makes the Google tokens in the name of apigee-runtime.
resource "google_project_service_identity" "apigee" {
  provider = google-beta

  project = var.project_id
  service = "apigee.googleapis.com"

  depends_on = [google_project_service.enabled]
}

resource "google_service_account_iam_member" "apigee_makes_tokens" {
  service_account_id = google_service_account.apigee_runtime.name
  role               = "roles/iam.serviceAccountTokenCreator"
  member             = google_project_service_identity.apigee.member
}

# --- the Cloud Run services ---

resource "google_secret_manager_secret_iam_member" "commentary_api_reads_key" {
  secret_id = google_secret_manager_secret.llm_api_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.commentary_api.member
}

resource "google_storage_bucket_iam_member" "commentary_llm_reads_models" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectViewer"
  member = google_service_account.commentary_llm.member
}

# --- gateway-deployer ---

# Apigee's ready-made roles that can deploy can also read key value map entries, and with them the private signing key.
# This one cannot read them directly, but a proxy it deploys can. So whoever can start the deploy workflow on the branch in
# github.tf can get at the key. Required reviewers put a second person in between, but GitHub's Free, Pro and Team plans have
# them for public repositories only. Without them, the branch and environment rules are the only protection.
resource "google_project_iam_custom_role" "gateway_deployer" {
  role_id     = "gatewayDeployer"
  title       = "Gateway deployer"
  description = "Imports and deploys proxies and shared flows, updates API products and the debug mask"

  permissions = [
    "apigee.apiproductattributes.createOrUpdateAll",
    "apigee.apiproductattributes.get",
    "apigee.apiproductattributes.list",
    "apigee.apiproductattributes.update",
    "apigee.apiproducts.create",
    "apigee.apiproducts.get",
    "apigee.apiproducts.list",
    "apigee.apiproducts.update",
    "apigee.deployments.create",
    "apigee.deployments.delete",
    "apigee.deployments.get",
    "apigee.deployments.list",
    "apigee.deployments.update",
    "apigee.envgroupattachments.get",
    "apigee.envgroupattachments.list",
    "apigee.envgroups.get",
    "apigee.envgroups.list",
    "apigee.environments.get",
    "apigee.environments.list",
    "apigee.maskconfigs.get",
    "apigee.maskconfigs.update",
    "apigee.operations.get",
    "apigee.operations.list",
    "apigee.organizations.get",
    "apigee.projectorganizations.get",
    "apigee.proxies.create",
    "apigee.proxies.get",
    "apigee.proxies.list",
    "apigee.proxies.update",
    "apigee.proxyrevisions.deploy",
    "apigee.proxyrevisions.get",
    "apigee.proxyrevisions.list",
    "apigee.proxyrevisions.undeploy",
    "apigee.proxyrevisions.update",
    "apigee.sharedflowrevisions.deploy",
    "apigee.sharedflowrevisions.get",
    "apigee.sharedflowrevisions.list",
    "apigee.sharedflowrevisions.undeploy",
    "apigee.sharedflowrevisions.update",
    "apigee.sharedflows.create",
    "apigee.sharedflows.get",
    "apigee.sharedflows.list",
  ]

  depends_on = [google_project_service.enabled]
}

resource "google_project_iam_member" "gateway_deployer" {
  project = var.project_id
  role    = google_project_iam_custom_role.gateway_deployer.id
  member  = google_service_account.gateway_deployer.member
}

# Apigee asks for this when a proxy is deployed with a service account.
resource "google_service_account_iam_member" "deployer_uses_runtime" {
  service_account_id = google_service_account.apigee_runtime.name
  role               = "roles/iam.serviceAccountUser"
  member             = google_service_account.gateway_deployer.member
}
