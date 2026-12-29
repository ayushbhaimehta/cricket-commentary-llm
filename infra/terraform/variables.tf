variable "project_id" {
  description = "An existing project with billing, used for nothing else: an Apigee organisation belongs to one project."
  type        = string

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{4,28}[a-z0-9]$", var.project_id))
    error_message = "Use the project id (6 to 30 lower-case letters, digits and hyphens), not its name or number."
  }
}

variable "region" {
  description = "Region of the Apigee instance, Cloud Run, the images and the model file."
  type        = string
  default     = "us-central1"

  validation {
    condition     = can(regex("^[a-z]+-[a-z]+[0-9]+$", var.region))
    error_message = "Use a region such as us-central1, not a zone such as us-central1-a."
  }
}

variable "analytics_region" {
  description = "Where Apigee keeps its analytics. Cannot be changed later. Not every region is allowed: see the Apigee locations page."
  type        = string
  default     = "us-central1"
}

variable "apigee_environment_type" {
  description = "MCP needs COMPREHENSIVE; the LLM token policies and Model Armor need at least INTERMEDIATE. Null lets Apigee decide: use that only if it refuses a type for an evaluation organisation."
  type        = string
  default     = "COMPREHENSIVE"

  validation {
    condition     = var.apigee_environment_type == null || contains(["INTERMEDIATE", "COMPREHENSIVE"], coalesce(var.apigee_environment_type, "unset"))
    error_message = "Use INTERMEDIATE, COMPREHENSIVE or null. A BASE environment cannot run these proxies."
  }
}

variable "hostnames" {
  description = "Your own host names, one per environment, each with an A record to the output gateway_ip. Null uses free nip.io names, which are for tests only."
  type = object({
    test = string
    prod = string
  })
  default = null

  validation {
    condition     = var.hostnames == null ? true : var.hostnames.test != var.hostnames.prod
    error_message = "The two environments need different host names."
  }
}

variable "enable_api_hub" {
  description = "Creates API hub, which commentary-mcp-v1 needs. It is free, but after removal it cannot be created again in the same project for 7 days."
  type        = bool
  default     = false
}

variable "backup_model" {
  description = "Who takes over when the own model fails: \"gemini\" on Vertex AI, or \"own\", a second model on Cloud Run. FREE_TRIAL.md uses \"own\" and disables the Vertex target."
  type        = string
  default     = "gemini"

  validation {
    condition     = contains(["gemini", "own"], var.backup_model)
    error_message = "Use gemini or own."
  }
}

variable "backup_model_file" {
  description = "Name of the second GGUF file in the model bucket, for backup_model = \"own\"."
  type        = string
  default     = "qwen3-4b-instruct-2507-base-Q4_K_M.gguf"

  validation {
    condition     = can(regex("^[A-Za-z0-9._-]+\\.gguf$", var.backup_model_file))
    error_message = "Use a file name that ends in .gguf, without a folder."
  }
}

variable "vertex_location" {
  description = "Vertex AI location of the backup model: global, or a region that serves it."
  type        = string
  default     = "global"
}

variable "vertex_model" {
  description = "Gemini model that takes over when the own model fails. It must accept the thinking level minimal, which llm-v1 asks for."
  type        = string
  default     = "gemini-3.5-flash-lite"

  validation {
    condition     = can(regex("^gemini-", var.vertex_model))
    error_message = "Use a gemini-* name without google/ in front: llm-v1 adds that itself."
  }
}

variable "commentary_api_tag" {
  description = "Tag of the commentary-api image. Give every build a new one: Terraform cannot see that an old tag moved."
  type        = string
  default     = "v1"
}

variable "commentary_api_max_instances" {
  description = "Upper limit for commentary-api, which also limits its cost. One is enough: it mostly waits for the model."
  type        = number
  default     = 1

  validation {
    condition     = var.commentary_api_max_instances >= 1 && var.commentary_api_max_instances <= 10
    error_message = "Choose 1 to 10."
  }
}

variable "llm_environment" {
  description = "Apigee environment whose llm-v1 the commentary API calls. There is one commentary API for both environments."
  type        = string
  default     = "prod"

  validation {
    condition     = contains(["test", "prod"], var.llm_environment)
    error_message = "Use test or prod."
  }
}

variable "model_file" {
  description = "Name of the GGUF file in the model bucket."
  type        = string
  default     = "cricket-commentary-qwen3-4b-Q4_K_M.gguf"

  validation {
    condition     = can(regex("^[A-Za-z0-9._-]+\\.gguf$", var.model_file))
    error_message = "Use a file name that ends in .gguf, without a folder."
  }
}

variable "llm_min_instances" {
  description = "0 stops the model (and the backup of backup_model = \"own\") when nobody calls. 1 avoids the slow first line, for about 105 USD a month (CPU) or 760 USD (GPU)."
  type        = number
  default     = 0

  validation {
    condition     = contains([0, 1], var.llm_min_instances)
    error_message = "Use 0 or 1."
  }
}

variable "llm_max_instances" {
  description = "Upper limit for commentary-llm, the most expensive part."
  type        = number
  default     = 1

  validation {
    condition     = var.llm_max_instances >= 1 && var.llm_max_instances <= 3
    error_message = "Choose 1 to 3."
  }
}

variable "llm_gpu_enabled" {
  description = "Runs the model on one NVIDIA L4 instead of 8 CPUs. Needs GPU quota."
  type        = bool
  default     = false

  validation {
    condition     = !var.llm_gpu_enabled || contains(["asia-south1", "asia-southeast1", "europe-west1", "europe-west4", "us-central1", "us-east4"], var.region)
    error_message = "Cloud Run has no L4 GPU in this region."
  }
}

variable "github_repository_id" {
  description = "Numeric id of the one repository that may deploy (gh api repos/OWNER/REPO --jq .id). A name could be taken over by someone else, an id cannot. Empty: no access for GitHub, and no sign-in outputs."
  type        = string
  default     = ""

  validation {
    condition     = can(regex("^[0-9]*$", var.github_repository_id))
    error_message = "Use the numeric repository id, not OWNER/REPO."
  }
}

variable "github_environments" {
  description = "GitHub environments whose jobs may deploy. Give each one required reviewers, where the GitHub plan has them."
  type        = list(string)
  default     = ["test", "prod"]

  validation {
    condition     = length(var.github_environments) > 0 && alltrue([for name in var.github_environments : can(regex("^[A-Za-z0-9_-]+$", name))])
    error_message = "Name at least one environment, with letters, digits, hyphens and underscores only."
  }
}

variable "github_branch" {
  description = "Only runs on this branch may deploy."
  type        = string
  default     = "main"

  validation {
    condition     = can(regex("^[A-Za-z0-9._/-]+$", var.github_branch))
    error_message = "Use a plain branch name such as main."
  }
}

variable "billing_account_id" {
  description = "Billing account (XXXXXX-XXXXXX-XXXXXX) for the budget. Empty: no budget and no alerts."
  type        = string
  default     = ""

  validation {
    condition     = var.billing_account_id == "" || can(regex("^[0-9A-F]{6}-[0-9A-F]{6}-[0-9A-F]{6}$", var.billing_account_id))
    error_message = "Use the form XXXXXX-XXXXXX-XXXXXX, or leave it empty."
  }
}

variable "monthly_budget" {
  description = "Monthly budget in whole units of the billing account's currency. It only sends e-mails; it does not stop anything."
  type        = number
  default     = 50

  validation {
    condition     = var.monthly_budget >= 1 && floor(var.monthly_budget) == var.monthly_budget
    error_message = "Use a whole number of at least 1."
  }
}
