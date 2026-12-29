# Way in from the internet: global external load balancer -> Private Service Connect -> Apigee.
# This is Google's documented route for an organisation without VPC peering.

resource "google_compute_network" "gateway" {
  name                    = "commentary-gateway"
  auto_create_subnetworks = false

  depends_on = [google_project_service.enabled]
}

# The connection to Apigee takes one address; /28 is close to the smallest subnet Google allows.
resource "google_compute_subnetwork" "gateway" {
  name          = "commentary-gateway"
  region        = var.region
  network       = google_compute_network.gateway.id
  ip_cidr_range = "10.10.0.0/28"
}

resource "google_compute_region_network_endpoint_group" "apigee" {
  name                  = "commentary-apigee"
  region                = var.region
  network_endpoint_type = "PRIVATE_SERVICE_CONNECT"
  psc_target_service    = google_apigee_instance.runtime.service_attachment
  network               = google_compute_network.gateway.id
  subnetwork            = google_compute_subnetwork.gateway.id
}

resource "google_compute_backend_service" "apigee" {
  name                  = "commentary-apigee"
  load_balancing_scheme = "EXTERNAL_MANAGED"
  protocol              = "HTTPS"

  # Longer than the 75 seconds commentary-v1 waits for the API, so that the caller gets the gateway's own error.
  timeout_sec = 120

  # Replaces what the caller sent. Otherwise anyone could invent an address and slip past the limits that count by address.
  custom_request_headers = ["X-Forwarded-For:{client_ip_address},{server_ip_address}"]

  backend {
    group = google_compute_region_network_endpoint_group.apigee.id
  }
}

resource "google_compute_url_map" "gateway" {
  name            = "commentary-gateway"
  default_service = google_compute_backend_service.apigee.id
}

resource "google_compute_global_address" "gateway" {
  name = "commentary-gateway"

  depends_on = [google_project_service.enabled]
}

locals {
  nip_io_name = "${replace(google_compute_global_address.gateway.address, ".", "-")}.nip.io"

  hostnames = var.hostnames != null ? var.hostnames : {
    test = "test.${local.nip_io_name}"
    prod = "prod.${local.nip_io_name}"
  }
}

# A certificate cannot be edited, so its name follows its host names and a new one is made before the old one goes.
resource "google_compute_managed_ssl_certificate" "gateway" {
  name = "commentary-gateway-${substr(sha1(join(",", values(local.hostnames))), 0, 8)}"

  managed {
    domains = values(local.hostnames)
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "google_compute_ssl_policy" "gateway" {
  name            = "commentary-gateway"
  profile         = "MODERN"
  min_tls_version = "TLS_1_2"

  depends_on = [google_project_service.enabled]
}

resource "google_compute_target_https_proxy" "gateway" {
  name             = "commentary-gateway"
  url_map          = google_compute_url_map.gateway.id
  ssl_certificates = [google_compute_managed_ssl_certificate.gateway.id]
  ssl_policy       = google_compute_ssl_policy.gateway.id
}

# Only port 443. Nothing answers on port 80, so a token is never sent in clear text by mistake.
resource "google_compute_global_forwarding_rule" "gateway" {
  name                  = "commentary-gateway"
  load_balancing_scheme = "EXTERNAL_MANAGED"
  ip_address            = google_compute_global_address.gateway.id
  port_range            = "443"
  target                = google_compute_target_https_proxy.gateway.id
}
