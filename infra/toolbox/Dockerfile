# Every command line tool the Google Cloud set-up needs, in one container: gcloud, Terraform, apigeecli, Python, openssl.
# Nothing has to be installed on the computer itself, and it works where Windows blocks Terraform's plugins.
#
#   docker build -t gateway-toolbox infra/toolbox
#
# How to start it: infra/terraform/FREE_TRIAL.md
FROM gcr.io/google.com/cloudsdktool/google-cloud-cli:596.0.2-alpine@sha256:8fb992c4b791d5dd4d24d4ffabdcc0c30ebaed05b058ae6a4b02b6f2d3b00914

ARG TERRAFORM_VERSION=1.17.3
ARG TERRAFORM_SHA256=c020da3e2b9e6ab1484119034bfe4233aa2b1669fc10e2455edded020ccd0510
ARG APIGEECLI_VERSION=v2.17.0
ARG APIGEECLI_SHA256=42373b4690aefaab40ab4533f54a0d432ba5fae6cf408bfd9f4d38eebbc990a1

RUN apk add --no-cache openssl python3 py3-pydantic py3-yaml \
 && curl -sSfL -o /tmp/terraform.zip "https://releases.hashicorp.com/terraform/${TERRAFORM_VERSION}/terraform_${TERRAFORM_VERSION}_linux_amd64.zip" \
 && echo "$TERRAFORM_SHA256  /tmp/terraform.zip" | sha256sum -c - \
 && unzip -q /tmp/terraform.zip terraform -d /usr/local/bin \
 && curl -sSfL -o /tmp/apigeecli.zip "https://github.com/apigee/apigeecli/releases/download/${APIGEECLI_VERSION}/apigeecli_${APIGEECLI_VERSION}_Linux_x86_64.zip" \
 && echo "$APIGEECLI_SHA256  /tmp/apigeecli.zip" | sha256sum -c - \
 && unzip -q -j /tmp/apigeecli.zip "apigeecli_${APIGEECLI_VERSION}_Linux_x86_64/apigeecli" -d /usr/local/bin \
 && rm /tmp/terraform.zip /tmp/apigeecli.zip

# Terraform's plugins stay in a volume, not in the repository's folder.
ENV TF_DATA_DIR=/terraform-data CHECKPOINT_DISABLE=1
WORKDIR /repo/infra/terraform
CMD ["bash"]
