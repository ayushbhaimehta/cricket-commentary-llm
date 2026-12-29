# Optional. Apigee's MCP proxies (commentary-mcp-v1) only work in a project with API hub and with Apigee attached to it.

locals {
  api_hub = var.enable_api_hub ? toset(["hub"]) : toset([])
}

resource "google_project_service_identity" "api_hub" {
  provider = google-beta
  for_each = local.api_hub

  project = var.project_id
  service = "apihub.googleapis.com"

  depends_on = [google_project_service.enabled]
}

resource "google_project_iam_member" "api_hub" {
  for_each = var.enable_api_hub ? toset(["roles/apihub.admin", "roles/apihub.runtimeProjectServiceAgent"]) : toset([])

  project = var.project_id
  role    = each.value
  member  = google_project_service_identity.api_hub["hub"].member
}

resource "google_apihub_host_project_registration" "hub" {
  for_each = local.api_hub

  location                     = var.region
  host_project_registration_id = var.project_id
  gcp_project                  = "projects/${var.project_id}"

  # API hub makes an Apigee organisation of its own if it does not find one.
  depends_on = [google_apigee_instance.runtime, google_project_iam_member.api_hub]
}

resource "google_apihub_api_hub_instance" "hub" {
  for_each = local.api_hub

  location = var.region

  config {
    disable_search = true
  }

  depends_on = [google_apihub_host_project_registration.hub]
}

resource "google_apihub_runtime_project_attachment" "hub" {
  for_each = local.api_hub

  location                      = var.region
  runtime_project_attachment_id = var.project_id
  runtime_project               = "projects/${var.project_id}"

  depends_on = [google_apihub_api_hub_instance.hub]
}
