output "gateway_ip" {
  description = "Address of the load balancer. Your own host names need an A record to it."
  value       = google_compute_global_address.gateway.address
}

output "gateway_urls" {
  description = "Base address of each environment."
  value       = { for env, host in local.hostnames : env => "https://${host}" }
}

output "apigee_organization" {
  description = "Name of the Apigee organisation (the project id)."
  value       = google_apigee_organization.org.name
}

output "apigee_environment_types" {
  description = "Type Apigee gave each environment."
  value       = { for name, env in google_apigee_environment.env : name => env.type }
}

output "apigee_runtime_service_account" {
  description = "Service account to name when a proxy or shared flow is deployed."
  value       = google_service_account.apigee_runtime.email
}

output "gateway_deployer_service_account" {
  description = "Service account the deploy workflow signs in as."
  value       = google_service_account.gateway_deployer.email
}

output "workload_identity_provider" {
  description = "Provider name for the GitHub sign-in step. Null while github_repository_id is empty."
  value       = one([for github in google_iam_workload_identity_pool_provider.github : github.name])
}

output "image_repository" {
  description = "Where to push the commentary-api image."
  value       = google_artifact_registry_repository.images.registry_uri
}

output "model_bucket" {
  description = "Where to upload the GGUF file."
  value       = google_storage_bucket.models.url
}

output "llm_api_key_secret" {
  description = "Secret that needs a value before the commentary API can start."
  value       = google_secret_manager_secret.llm_api_key.secret_id
}
