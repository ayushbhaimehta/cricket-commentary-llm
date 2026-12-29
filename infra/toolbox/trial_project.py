"""Check the private toolbox login. With --create, create one empty project without linking billing."""

import argparse
import json
import os
import re
import secrets
import subprocess
from pathlib import Path

MARKER = Path("/root/trial-project-id")


class ProjectQuotaExceeded(SystemExit):
    """The create operation explicitly failed without allocating a project."""


def gcloud(*args):
    """Only JSON reaches the caller. Never print account names, token material or raw gcloud errors."""
    result = subprocess.run(["gcloud", *args, "--quiet", "--format=json"], capture_output=True, text=True, timeout=180)
    if result.returncode:
        if args[:2] == ("projects", "create") and "exceeded your allotted project quota" in result.stderr.lower():
            raise ProjectQuotaExceeded("Google rejected the new project because the project quota is full. "
                                       "Request capacity before retrying. No billing account was linked.")
        reason = next((s for s in ("PERMISSION_DENIED", "INVALID_ARGUMENT", "ALREADY_EXISTS", "NOT_FOUND",
                                   "RESOURCE_EXHAUSTED", "UNAUTHENTICATED", "SERVICE_DISABLED", "invalid_grant")
                       if s in result.stderr), "check sign-in and permissions")
        raise SystemExit(f"gcloud {' '.join(args[:2])} failed ({reason}). No further actions taken.")
    if args[:2] == ("auth", "application-default"):
        return None
    return json.loads(result.stdout or "null")


def prepare(create=False, *, marker=MARKER, run=gcloud):
    if len(run("auth", "list", "--filter=status:ACTIVE")) != 1:
        raise SystemExit("No active login. Sign in with the dedicated /root/.config Docker volume.")
    # Check the credentials Terraform will use without exposing an access token.
    run("auth", "application-default", "print-access-token")
    print("CLI and application default credentials are available.")
    count = len(run("billing", "accounts", "list", "--filter=open=true"))
    print(f"Open billing accounts visible: {count}. Verify Free Trial status and credits in the console.")
    if not marker.exists():
        if not create:
            print("No trial project recorded. Read-only check complete.")
            return
        project = "cricket-eval-" + secrets.token_hex(5)
        # Reserve the ID before the API call so a timeout never creates a second project on retry.
        with marker.open("x", encoding="ascii") as out:
            out.write(project + "\n")
        print(f"Reserved {project}. If creation fails, check this ID before retrying.")
        try:
            run("projects", "create", project, "--name=Cricket Commentary Eval", "--no-enable-cloud-apis")
        except ProjectQuotaExceeded:
            # Distinguish a definite quota rejection from a lost response after the project may have been created.
            marker.rename(marker.with_name(project + ".quota-rejected"))
            raise
    project = marker.read_text(encoding="ascii").strip()
    if not re.fullmatch("cricket-eval-[0-9a-f]{10}", project):
        raise SystemExit("Unexpected project marker. Inspect the private volume.")
    info = run("projects", "describe", project)
    if info.get("projectId") != project or info.get("lifecycleState") != "ACTIVE":
        raise SystemExit("Recorded project could not be verified as active.")
    billing = run("billing", "projects", "describe", project)
    if billing.get("projectId") != project:
        raise SystemExit("Could not verify billing status for the selected project.")
    print(f"Project {project} is active. Billing enabled: {bool(billing.get('billingEnabled'))}.")
    print("No billing links, API enablement, deployments or uploads were requested.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true", help="create an empty project if none is recorded in this volume")
    os.umask(0o077)
    prepare(parser.parse_args().create)
