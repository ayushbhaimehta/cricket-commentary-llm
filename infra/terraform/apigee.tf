# The free evaluation organisation: one instance, two environments, no VPC peering. Google deletes it after 60 days, and it
# cannot be extended or turned into a paid one.
resource "google_apigee_organization" "org" {
  project_id          = var.project_id
  display_name        = "Cricket commentary gateway"
  description         = "Evaluation organisation for the commentary API and its models"
  analytics_region    = var.analytics_region
  runtime_type        = "CLOUD"
  billing_type        = "EVALUATION"
  disable_vpc_peering = true

  depends_on = [google_project_service.enabled]

  timeouts {
    create = "90m"
  }
}

resource "google_apigee_instance" "runtime" {
  name     = "runtime-1"
  location = var.region
  org_id   = google_apigee_organization.org.id

  timeouts {
    create = "90m"
  }
}

resource "google_apigee_environment" "env" {
  for_each = local.environments

  name         = each.key
  display_name = each.key
  org_id       = google_apigee_organization.org.id
  type         = var.apigee_environment_type

  # /token, /health and the MCP metadata are limited by caller address. The load balancer writes this header anew, with the
  # caller first (network.tf), so 0 is right even if something behind it adds an address.
  client_ip_resolution_config {
    header_index_algorithm {
      ip_header_name  = "X-Forwarded-For"
      ip_header_index = 0
    }
  }
}

# Google documents environment types for pay-as-you-go only, so look at what an evaluation organisation really made.
check "environment_type" {
  assert {
    condition     = alltrue([for env in google_apigee_environment.env : contains(["INTERMEDIATE", "COMPREHENSIVE"], coalesce(env.type, "not reported"))])
    error_message = "Apigee did not report an INTERMEDIATE or COMPREHENSIVE environment. If deploying a proxy fails, this is the first thing to look at."
  }
}

resource "google_apigee_instance_attachment" "env" {
  for_each = local.environments

  instance_id = google_apigee_instance.runtime.id
  environment = google_apigee_environment.env[each.key].name
}

resource "google_apigee_envgroup" "group" {
  for_each = local.environments

  name      = each.key
  org_id    = google_apigee_organization.org.id
  hostnames = [local.hostnames[each.key]]
}

resource "google_apigee_envgroup_attachment" "env" {
  for_each = local.environments

  envgroup_id = google_apigee_envgroup.group[each.key].id
  environment = google_apigee_environment.env[each.key].name
}

locals {
  target_hosts = {
    commentary-api = trimprefix(google_cloud_run_v2_service.commentary_api.uri, "https://")
    own-llm        = trimprefix(google_cloud_run_v2_service.commentary_llm["commentary-llm"].uri, "https://")

    # Keep the target for proxy validation, but never send a trial request to Vertex, even with an old product.
    vertex-ai = var.backup_model == "own" ? "unused.invalid" : (
      var.vertex_location == "global" ? "aiplatform.googleapis.com" : "${var.vertex_location}-aiplatform.googleapis.com"
    )

    # llm-v1 names this server, so it has to exist, also when Gemini is the backup and nothing ever calls it.
    backup-llm = local.backup_llm_url == null ? "unused.invalid" : trimprefix(local.backup_llm_url, "https://")
  }

  backup_llm_url = one([for name, service in google_cloud_run_v2_service.commentary_llm : service.uri if name == "commentary-llm-backup"])

  # Settings the proxies read at run time. Nothing secret belongs here: these values are in the Terraform state.
  gateway_config = {
    gcp-project             = var.project_id
    vertex-location         = var.vertex_location
    vertex-model            = var.vertex_model
    commentary-api-audience = google_cloud_run_v2_service.commentary_api.uri
    own-llm-audience        = google_cloud_run_v2_service.commentary_llm["commentary-llm"].uri

    # "none" makes Gemini the backup.
    backup-llm-audience = coalesce(local.backup_llm_url, "none")
    backup-llm-model    = local.backup_llm_url == null ? "none" : local.backup_llm_name
  }

  env_targets = { for pair in setproduct(local.environments, keys(local.target_hosts)) : "${pair[0]}/${pair[1]}" => { env = pair[0], name = pair[1] } }
  env_config  = { for pair in setproduct(local.environments, keys(local.gateway_config)) : "${pair[0]}/${pair[1]}" => { env = pair[0], name = pair[1] } }
}

resource "google_apigee_target_server" "backend" {
  for_each = local.env_targets

  env_id   = google_apigee_environment.env[each.value.env].id
  name     = each.value.name
  host     = local.target_hosts[each.value.name]
  port     = 443
  protocol = "HTTP"

  # Google tokens travel over these connections, so a bad certificate must stop the call.
  s_sl_info {
    enabled = true
    enforce = true
  }
}

resource "google_apigee_environment_keyvaluemaps" "config" {
  for_each = local.environments

  env_id = google_apigee_environment.env[each.key].id
  name   = "gateway-config"

  depends_on = [google_apigee_instance_attachment.env]
}

resource "google_apigee_environment_keyvaluemaps_entries" "config" {
  for_each = local.env_config

  env_keyvaluemap_id = google_apigee_environment_keyvaluemaps.config[each.value.env].id
  name               = each.value.name
  value              = local.gateway_config[each.value.name]
}

# Created empty on purpose. A value set here would be readable in the Terraform state, so the token signing keys are loaded
# with the Apigee API: see README.md, step 5.
resource "google_apigee_environment_keyvaluemaps" "keys" {
  for_each = local.environments

  env_id = google_apigee_environment.env[each.key].id
  name   = "gateway-keys"

  depends_on = [google_apigee_instance_attachment.env]
}
