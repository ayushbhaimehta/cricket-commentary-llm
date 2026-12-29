# What Terraform would create for each backup model, worked out with stand-ins for Google: no account, no network, nothing is made.
#
#   terraform test

mock_provider "google" {
  mock_resource "google_cloud_run_v2_service" {
    defaults = {
      uri = "https://service-abc123-uc.a.run.app"
    }
  }
  mock_resource "google_service_account" {
    defaults = {
      name   = "projects/example-project/serviceAccounts/someone@example-project.iam.gserviceaccount.com"
      email  = "someone@example-project.iam.gserviceaccount.com"
      member = "serviceAccount:someone@example-project.iam.gserviceaccount.com"
    }
  }
}

mock_provider "google-beta" {
  mock_resource "google_project_service_identity" {
    defaults = {
      member = "serviceAccount:service-123456789012@gcp-sa-apigee.iam.gserviceaccount.com"
    }
  }
}

variables {
  project_id = "example-project"
}

run "gemini_is_the_default_backup" {
  command = apply

  assert {
    condition     = keys(google_cloud_run_v2_service.commentary_llm) == ["commentary-llm"]
    error_message = "One model service is enough when Gemini is the backup."
  }
  assert {
    condition     = local.gateway_config["backup-llm-audience"] == "none" && local.gateway_config["backup-llm-model"] == "none"
    error_message = "none is what tells llm-v1 to use Gemini."
  }
  assert {
    condition     = contains(local.services, "aiplatform.googleapis.com") && contains(keys(google_project_iam_member.apigee_runtime), "roles/aiplatform.user")
    error_message = "Gemini needs its API and the role."
  }
}

run "an_own_backup_costs_no_gemini" {
  command = apply

  variables {
    backup_model = "own"
  }

  assert {
    condition     = keys(google_cloud_run_v2_service.commentary_llm) == ["commentary-llm", "commentary-llm-backup"]
    error_message = "The second model service is missing."
  }
  assert {
    condition     = contains(google_cloud_run_v2_service.commentary_llm["commentary-llm-backup"].template[0].containers[0].args, "/models/qwen3-4b-instruct-2507-base-Q4_K_M.gguf")
    error_message = "The backup must run the second file."
  }
  assert {
    condition     = contains(google_cloud_run_v2_service.commentary_llm["commentary-llm"].template[0].containers[0].args, "/models/cricket-commentary-qwen3-4b-Q4_K_M.gguf")
    error_message = "The first service must still run the fine-tuned file."
  }
  assert {
    condition     = local.gateway_config["backup-llm-audience"] == "https://service-abc123-uc.a.run.app" && local.gateway_config["backup-llm-model"] == "qwen3-4b-instruct-2507-base-q4_k_m"
    error_message = "llm-v1 needs the address and the name of the backup."
  }
  assert {
    condition     = local.target_hosts["backup-llm"] == "service-abc123-uc.a.run.app"
    error_message = "The target server must point to the backup, without https://."
  }
  assert {
    condition     = contains(keys(google_cloud_run_v2_service_iam_binding.only_apigee_invokes), "commentary-llm-backup")
    error_message = "Only Apigee may call the backup, and it must be allowed to."
  }
  assert {
    condition     = !contains(local.services, "aiplatform.googleapis.com") && !contains(keys(google_project_iam_member.apigee_runtime), "roles/aiplatform.user")
    error_message = "Without Gemini neither its API nor its role is needed."
  }
  assert {
    condition     = local.target_hosts["vertex-ai"] == "unused.invalid"
    error_message = "An old product must not route trial traffic to Vertex."
  }
}

run "weekend_demo" {
  command = apply

  variables {
    backup_model = "own"
    model_file   = "cricket-commentary-qwen3-4b-v2-Q4_K_M.gguf"
  }

  assert {
    condition     = google_apigee_organization.org.billing_type == "EVALUATION" && length(google_cloud_run_v2_service.commentary_llm) == 2
    error_message = "The demo requires an evaluation organisation and two models."
  }
  assert {
    condition     = local.llms["commentary-llm"].file != local.llms["commentary-llm-backup"].file && !var.llm_gpu_enabled && var.llm_min_instances == 0 && var.llm_max_instances == 1
    error_message = "Use two different model files and at most one CPU instance of each service, scaling to zero."
  }
  assert {
    condition     = local.target_hosts["vertex-ai"] == "unused.invalid" && !contains(local.services, "apihub.googleapis.com")
    error_message = "The demo needs neither Vertex nor API hub."
  }
}

run "only_these_two" {
  command = plan

  variables {
    backup_model = "something-else"
  }

  expect_failures = [var.backup_model]
}
