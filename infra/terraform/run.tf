# These services take traffic from anywhere, because Apigee calls them from outside this project's network. Cloud Run itself
# refuses every caller without the run.invoker role (iam.tf), before a container starts.

resource "google_cloud_run_v2_service" "commentary_api" {
  name                 = "commentary-api"
  location             = var.region
  description          = "Writes and fact-checks one line of commentary"
  ingress              = "INGRESS_TRAFFIC_ALL"
  invoker_iam_disabled = false
  deletion_protection  = false

  template {
    service_account                  = google_service_account.commentary_api.email
    timeout                          = "120s"
    max_instance_request_concurrency = 40

    scaling {
      min_instance_count = 0
      max_instance_count = var.commentary_api_max_instances
    }

    containers {
      image = "${google_artifact_registry_repository.images.registry_uri}/commentary-api:${var.commentary_api_tag}"

      # Cloud Run sets PORT to this number itself and refuses a PORT variable below.
      ports {
        container_port = 8000
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "512Mi"
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }

      env {
        name  = "HOST"
        value = "0.0.0.0"
      }
      env {
        name  = "COMMENTARY_BACKEND"
        value = "openai"
      }
      env {
        name  = "LLM_BASE_URL"
        value = "https://${local.hostnames[var.llm_environment]}/llm/v1"
      }
      env {
        # llm-v1 needs up to 28 seconds when it has to ask Gemini. The API may ask twice, hence the 120 seconds above.
        name  = "LLM_TIMEOUT_S"
        value = "30"
      }
      env {
        name  = "LLM_MODEL"
        value = "cricket-commentary"
      }
      env {
        name  = "MODEL_LABEL"
        value = lower(trimsuffix(var.model_file, ".gguf"))
      }
      env {
        name  = "GUARDRAIL"
        value = "on"
      }
      env {
        name = "LLM_API_KEY"
        value_source {
          secret_key_ref {
            secret = google_secret_manager_secret.llm_api_key.secret_id
            # Read when an instance starts, so a new key needs no Terraform run.
            version = "latest"
          }
        }
      }

      # A port check, not /health: /health asks the gateway for its models, which would spend quota at every start.
      startup_probe {
        period_seconds    = 2
        timeout_seconds   = 2
        failure_threshold = 30

        tcp_socket {
          port = 8000
        }
      }
    }
  }

  depends_on = [google_secret_manager_secret_iam_member.commentary_api_reads_key]
}

locals {
  # As in docker-compose.yml: two requests at a time, 1,024 tokens each (a request is about 180).
  llm_slots = 2

  # An L4 needs at least 4 CPUs and 16 GiB. On CPU, 8 GiB holds the 2.5 GB file, its working memory and the prompt cache.
  llm_cpu    = var.llm_gpu_enabled ? "4" : "8"
  llm_memory = var.llm_gpu_enabled ? "16Gi" : "8Gi"
  llm_tag    = var.llm_gpu_enabled ? "server-cuda-b12808" : "server-b12808"

  # The backup is the same server with another file, so everything below holds for both.
  llms = merge(
    { commentary-llm = { file = var.model_file, alias = "cricket-commentary", description = "Fine-tuned Qwen3-4B on llama.cpp" } },
    var.backup_model == "own" ? {
      commentary-llm-backup = { file = var.backup_model_file, alias = local.backup_llm_name, description = "Takes over when commentary-llm fails" }
    } : {},
  )

  # Lower case and no other signs: the name goes into headers and the log.
  backup_llm_name = lower(trimsuffix(var.backup_model_file, ".gguf"))
}

resource "google_cloud_run_v2_service" "commentary_llm" {
  for_each = local.llms

  name                 = each.key
  location             = var.region
  description          = each.value.description
  ingress              = "INGRESS_TRAFFIC_ALL"
  invoker_iam_disabled = false
  deletion_protection  = false

  template {
    service_account               = google_service_account.commentary_llm.email
    execution_environment         = "EXECUTION_ENVIRONMENT_GEN2"
    timeout                       = "60s"
    gpu_zonal_redundancy_disabled = var.llm_gpu_enabled ? true : null

    # The model answers this many at a time. A further request belongs on another instance, not in a queue: llm-v1 gives up
    # after 15 seconds and then skips this model for 30.
    max_instance_request_concurrency = local.llm_slots

    scaling {
      min_instance_count = var.llm_min_instances
      max_instance_count = var.llm_max_instances
    }

    dynamic "node_selector" {
      for_each = var.llm_gpu_enabled ? ["nvidia-l4"] : []
      content {
        accelerator = node_selector.value
      }
    }

    containers {
      image = "${google_artifact_registry_repository.ghcr.registry_uri}/ggml-org/llama.cpp:${local.llm_tag}"

      # The flags of docker-compose.yml, and three for Cloud Run: read the file once instead of mapping it over the network,
      # keep the prompt cache (8 GiB by default) inside the memory limit, and serve no web page.
      args = [
        "-m", "/models/${each.value.file}",
        "--host", "0.0.0.0",
        "--port", "8081",
        "--ctx-size", tostring(local.llm_slots * 1024),
        "--parallel", tostring(local.llm_slots),
        "--threads", local.llm_cpu,
        "--alias", each.value.alias,
        "--load-mode", "none",
        "--cache-ram", "256",
        "--no-webui",
      ]

      ports {
        container_port = 8081
      }

      resources {
        limits = merge(
          {
            cpu    = local.llm_cpu
            memory = local.llm_memory
          },
          var.llm_gpu_enabled ? { "nvidia.com/gpu" = "1" } : {},
        )
        # A GPU is only sold for as long as the instance lives, not per request.
        cpu_idle          = !var.llm_gpu_enabled
        startup_cpu_boost = true
      }

      dynamic "env" {
        for_each = var.llm_gpu_enabled ? ["999"] : []
        content {
          name  = "LLAMA_ARG_N_GPU_LAYERS"
          value = env.value
        }
      }

      volume_mounts {
        name       = "models"
        mount_path = "/models"
      }

      # /health answers 503 until the model is loaded. 60 x 10 seconds is the longest Cloud Run allows without a GPU.
      startup_probe {
        period_seconds    = 10
        timeout_seconds   = 5
        failure_threshold = 60

        http_get {
          path = "/health"
          port = 8081
        }
      }
    }

    volumes {
      name = "models"
      gcs {
        bucket    = google_storage_bucket.models.name
        read_only = true
      }
    }
  }

  depends_on = [google_storage_bucket_iam_member.commentary_llm_reads_models]
}
