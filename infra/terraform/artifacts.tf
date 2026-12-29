# What must exist before the Cloud Run services can start: images, the model file and the API key.

resource "google_artifact_registry_repository" "images" {
  location      = var.region
  repository_id = "commentary"
  description   = "Images built from this repository"
  format        = "DOCKER"

  depends_on = [google_project_service.enabled]
}

# Cloud Run can pull public ghcr.io images itself, but keeps them for an hour only. This copy in the project means that the
# model still starts when ghcr.io is down.
resource "google_artifact_registry_repository" "ghcr" {
  location      = var.region
  repository_id = "ghcr"
  description   = "Pull-through cache of ghcr.io"
  format        = "DOCKER"
  mode          = "REMOTE_REPOSITORY"

  remote_repository_config {
    description = "GitHub Container Registry"

    common_repository {
      uri = "https://ghcr.io"
    }
  }

  depends_on = [google_project_service.enabled]
}

resource "google_storage_bucket" "models" {
  name                        = "${var.project_id}-commentary-models"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # The model file is a copy, so destroying the platform may delete it.
  force_destroy = true

  depends_on = [google_project_service.enabled]
}

# The key commentary-api shows to llm-v1. Only the empty secret is made here; the value is added by hand, so that it never
# enters the Terraform state.
resource "google_secret_manager_secret" "llm_api_key" {
  secret_id = "commentary-llm-api-key"

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled]
}
