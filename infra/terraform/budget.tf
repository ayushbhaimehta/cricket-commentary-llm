# E-mails the billing administrators. It does not stop any spending.
resource "google_billing_budget" "monthly" {
  for_each = var.billing_account_id == "" ? toset([]) : toset(["budget"])

  billing_account = var.billing_account_id
  display_name    = "Commentary gateway"

  budget_filter {
    projects        = ["projects/${data.google_project.this.number}"]
    calendar_period = "MONTH"

    # Free trial credit would otherwise hide the spending until the credit is gone.
    credit_types_treatment = "EXCLUDE_ALL_CREDITS"
  }

  amount {
    specified_amount {
      units = tostring(var.monthly_budget)
    }
  }

  dynamic "threshold_rules" {
    for_each = [0.25, 0.5, 0.9, 1]
    content {
      threshold_percent = threshold_rules.value
    }
  }

  depends_on = [google_project_service.enabled]
}
