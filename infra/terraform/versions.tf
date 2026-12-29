terraform {
  required_version = "~> 1.17.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "8.12.0"
    }
    # Only for google_project_service_identity, which the google provider does not have.
    google-beta = {
      source  = "hashicorp/google-beta"
      version = "8.12.0"
    }
  }

  # State is a local file by default. When more than one person applies, keep it in a private, versioned bucket:
  # backend "gcs" {
  #   bucket = "example-project-terraform-state"
  #   prefix = "commentary-gateway"
  # }
}

# The Billing Budgets API refuses a person's own login unless the calls are charged to a project, hence the last two lines.
provider "google" {
  project               = var.project_id
  region                = var.region
  user_project_override = true
  billing_project       = var.project_id
}

provider "google-beta" {
  project               = var.project_id
  region                = var.region
  user_project_override = true
  billing_project       = var.project_id
}
