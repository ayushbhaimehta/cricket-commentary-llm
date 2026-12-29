locals {
  environments = toset(["test", "prod"])

  services = toset(concat(
    var.backup_model == "gemini" ? ["aiplatform.googleapis.com"] : [],
    [
      "apigee.googleapis.com",
      "artifactregistry.googleapis.com",
      "cloudkms.googleapis.com",
      "cloudresourcemanager.googleapis.com",
      "compute.googleapis.com",
      "iam.googleapis.com",
      "iamcredentials.googleapis.com",
      "logging.googleapis.com",
      "run.googleapis.com",
      "secretmanager.googleapis.com",
      "serviceusage.googleapis.com",
      "storage.googleapis.com",
      "sts.googleapis.com",
    ],
    var.enable_api_hub ? ["apihub.googleapis.com"] : [],
    var.billing_account_id == "" ? [] : ["billingbudgets.googleapis.com"],
  ))
}

data "google_project" "this" {}

resource "google_project_service" "enabled" {
  for_each = local.services

  service            = each.value
  disable_on_destroy = false
}

# The gateway log (apigee-gateway) and the Cloud Run logs end up here. 30 days is the longest that costs nothing extra.
resource "google_logging_project_bucket_config" "default" {
  project        = var.project_id
  location       = "global"
  bucket_id      = "_Default"
  retention_days = 30

  depends_on = [google_project_service.enabled]
}
