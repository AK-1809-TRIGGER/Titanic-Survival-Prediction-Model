# Cloud deployment runbook (AWS ECS Fargate / Google Cloud Run)

This is a **locally tested deployment preparation example**, not a claim that
the service has been deployed on AWS or Google Cloud. No resources, cloud
accounts, keys, or costs are created by the repository. The commands below
are examples for an authorized operator in a dedicated sandbox. Confirm
permissions and billing before running them.

## Architecture

```
Kaggle train.csv -> train / evaluate (build time) -> serialized sklearn pipeline
                                                       |
                             container registry (ECR or Artifact Registry)
                                                       |
                              ECS Fargate task or Cloud Run revision
                                                       |
                                FastAPI /health, /predict; platform logs
```

The image installs only requirements for the API and generates the model at
build time. Runtime is a non-root user; inference has no network, database,
API-key or cloud-storage dependency. The process listens on the platform
`PORT` (8000 by default). `/health` checks that the model was initialized.
There is one model copy per worker process; begin with one process, measure
latency and memory, and scale horizontally. Use a new image version to
retrain/redeploy rather than modifying a running instance.

The API itself does **not** implement authentication or TLS. Keep it private.
For production, provide gateway/proxy authentication, TLS, rate limiting,
image scanning, load/security tests, alerting, monitoring of model quality,
and validation on new data. The sample CPU/memory/concurrency limits are
starting values, not measured capacity recommendations.

## Local release checks

```sh
python -m pip install -r requirements-dev.txt
python titanic.py
python -m unittest discover -s tests -v

# Linux/AMD64 image for both deployment examples.
RELEASE="$(git rev-parse --short=12 HEAD)"
docker build --platform linux/amd64 -t "titanic-predictor:$RELEASE" .
docker run --rm --name titanic-local -e PORT=8080 \
  -p 127.0.0.1:8080:8080 "titanic-predictor:$RELEASE"
# In a separate shell:
curl --fail http://127.0.0.1:8080/health
curl --fail -X POST http://127.0.0.1:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"pclass":1,"sex":"female","age":28,"fare":32}'
```

Local Python tests and direct Uvicorn API smoke tests were run; Docker engine
was unavailable in the verification environment. The image build, health
probe **inside** the image, cloud networking, IAM, and service rollout still
need live validation. Record the image digest, actual request outcomes,
CloudWatch/Cloud Logging results, and cleanup if you perform a real lab.

## AWS: ECR + ECS on Fargate

### Prerequisites and access

- AWS CLI v2, Docker, an authorized AWS identity (SSO/short-lived credentials),
  a target region and a dedicated ECR repository/cluster.
- An existing VPC, private subnets with connectivity for ECR image pulls and
  CloudWatch Logs (NAT or appropriate VPC endpoints), and a task security
  group. **Do not assign a public IP** or allow inbound traffic from
  `0.0.0.0/0`. Permit port 8000 only from a trusted private caller or
  internal load balancer security group. Obtain the VPC configuration from
  your administrator rather than opening arbitrary firewall rules.
- An ECS task execution role that trusts `ecs-tasks.amazonaws.com` and has
  permissions to pull the private image and send logs. The execution role is
  used by ECS, not application code; this API needs no task role because
  it makes no AWS calls. Restrict the deployment identity to the dedicated
  resources plus `iam:PassRole` for the specific execution role. Avoid
  administrator credentials.

Set placeholders in a local terminal. Never check credentials, private
network IDs or the rendered task definition into Git.

```sh
export AWS_REGION="<authorized-region>"
export ECR_REPO="<dedicated-ecr-repository>"
export CLUSTER="<dedicated-cluster>"
export SERVICE="titanic-predictor"
export LOG_GROUP="/ecs/titanic-predictor-demo"
export EXECUTION_ROLE_ARN="<existing-ecs-execution-role-arn>"
export PRIVATE_SUBNET_1="<private-subnet-id>"
export PRIVATE_SUBNET_2="<private-subnet-id>"
export TASK_SG="<task-security-group-id>"
RELEASE="$(git rev-parse --short=12 HEAD)"
```

Create a private repository only if one has not already been allocated for
this experiment. Immutable image tags make releases easier to reproduce.

```sh
aws ecr create-repository --region "$AWS_REGION" \
  --repository-name "$ECR_REPO" --image-tag-mutability IMMUTABLE
```

Push the build from the local-release step.

```sh
REPO_URI="$(aws ecr describe-repositories --region "$AWS_REGION" \
  --repository-names "$ECR_REPO" --query 'repositories[0].repositoryUri' \
  --output text)"
REGISTRY="${REPO_URI%%/*}"
IMAGE="$REPO_URI:$RELEASE"
aws ecr get-login-password --region "$AWS_REGION" | \
  docker login --username AWS --password-stdin "$REGISTRY"
docker tag "titanic-predictor:$RELEASE" "$IMAGE"
docker push "$IMAGE"
```

Create dedicated logs with short retention (skip creation if these are
already approved and exist), and create a dedicated cluster if needed.

```sh
aws logs create-log-group --region "$AWS_REGION" --log-group-name "$LOG_GROUP"
aws logs put-retention-policy --region "$AWS_REGION" --log-group-name "$LOG_GROUP" \
  --retention-in-days 7
aws ecs create-cluster --region "$AWS_REGION" --cluster-name "$CLUSTER"
```

The renderer performs only local JSON substitution. Review the generated
file (ignored by Git) before registering it.

```sh
python deploy/render_ecs_task.py --image "$IMAGE" \
  --execution-role "$EXECUTION_ROLE_ARN" --region "$AWS_REGION" \
  --log-group "$LOG_GROUP" > deploy/ecs-task.json
python -m json.tool deploy/ecs-task.json
TASK_DEF="$(aws ecs register-task-definition --region "$AWS_REGION" \
  --cli-input-json file://deploy/ecs-task.json \
  --query 'taskDefinition.taskDefinitionArn' --output text)"
aws ecs create-service --region "$AWS_REGION" --cluster "$CLUSTER" \
  --service-name "$SERVICE" --task-definition "$TASK_DEF" \
  --launch-type FARGATE --desired-count 1 \
  --network-configuration "awsvpcConfiguration={subnets=[$PRIVATE_SUBNET_1,$PRIVATE_SUBNET_2],securityGroups=[$TASK_SG],assignPublicIp=DISABLED}"
aws ecs wait services-stable --region "$AWS_REGION" --cluster "$CLUSTER" \
  --services "$SERVICE"
aws ecs describe-services --region "$AWS_REGION" --cluster "$CLUSTER" \
  --services "$SERVICE" --query 'services[0].{running:runningCount,desired:desiredCount,deployments:deployments}'
```

Check CloudWatch logs and ECS task health. Send a test request to the task's
private IP on port 8000 **from an approved VPC client** in the permitted
security group. There is no external URL in this minimal lab. For a stable
private endpoint, provision an approved internal load balancer and use its
HTTPS listener and security controls; that is deliberately outside this
sample. Tasks can be replaced and their private IPs can change.

For updates, register a new task definition referring to a new immutable
image tag/digest, then use `aws ecs update-service --task-definition ...`
with the same cluster and service. Monitor the rollout and retain the last
known good task definition for rollback.

**Cost and cleanup:** a Fargate service with desired count 1 runs and
can incur charges even with zero traffic. Image storage, logging, network
transfer, NAT gateways, VPC endpoints and load balancers can also incur
charges. Check pricing and budgets first. Budget alerts do not guarantee a
spending cap. When finished, scale to zero, then delete the *dedicated*
service; confirm the task stopped, remove only the experiment's image(s),
task-definition revisions, log group, and cluster if no other resources
use them. Do not delete shared VPC, IAM, log, or registry resources.

```sh
aws ecs update-service --region "$AWS_REGION" --cluster "$CLUSTER" \
  --service "$SERVICE" --desired-count 0
aws ecs wait services-stable --region "$AWS_REGION" --cluster "$CLUSTER" \
  --services "$SERVICE"
aws ecs delete-service --region "$AWS_REGION" --cluster "$CLUSTER" --service "$SERVICE"
# Verify dependencies no longer use this exact revision before deregistering it.
aws ecs deregister-task-definition --region "$AWS_REGION" --task-definition "$TASK_DEF"
# Delete only the experiment's unique image tag after verifying it is no longer in use.
aws ecr batch-delete-image --region "$AWS_REGION" --repository-name "$ECR_REPO" \
  --image-ids "imageTag=$RELEASE"
```

Remove the dedicated log group, empty repo, and empty cluster separately
after checking that they contain no other workloads. If you created
network resources or roles specifically for the lab, account for those
too.

Official references: [ECR image push](https://docs.aws.amazon.com/AmazonECR/latest/userguide/docker-push-ecr-image.html),
[ECS Fargate task definition](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task_definition_parameters.html),
[ECS execution role](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task_execution_IAM_role.html),
[Fargate private networking](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-tasks-services.html),
[AWS CLI Fargate tutorial](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ECS_AWSCLI_Fargate.html),
[Fargate pricing](https://aws.amazon.com/fargate/pricing/).

## Google Cloud: Artifact Registry + Cloud Run

### Prerequisites and access

Use an authorized, billing-enabled sandbox project with Cloud Run and
Artifact Registry APIs enabled, authenticated `gcloud` CLI, Docker, and
an existing dedicated runtime service account. Deployer permissions should
be scoped to the project/repository and service-account impersonation
needed for deployment (for example, Cloud Run Developer, Artifact Registry
Reader, and Service Account User on the runtime identity; pushing needs
Artifact Registry Writer). Application code has no Google Cloud API
calls, so grant the runtime service identity no additional data-access
roles. Do not create service account keys.

```sh
PROJECT_ID="<authorized-project>"
REGION="<authorized-region>"
ARTIFACT_REPO="<dedicated-docker-repository>"
SERVICE="titanic-predictor"
RUN_SA="<existing-runtime-service-account-email>"
RELEASE="$(git rev-parse --short=12 HEAD)"
```

Create a private repository if not already allocated and push the local
release image.

```sh
gcloud artifacts repositories create "$ARTIFACT_REPO" \
  --repository-format=docker --location="$REGION" --project="$PROJECT_ID"
gcloud auth configure-docker "$REGION-docker.pkg.dev"
IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/$ARTIFACT_REPO/titanic-predictor:$RELEASE"
docker tag "titanic-predictor:$RELEASE" "$IMAGE"
docker push "$IMAGE"
```

Deploy an **authenticated, internal-ingress** service, with zero minimum
instances, a modest maximum, and explicit port and concurrency.

```sh
gcloud run deploy "$SERVICE" --project="$PROJECT_ID" --region="$REGION" \
  --image="$IMAGE" --service-account="$RUN_SA" \
  --ingress=internal --no-allow-unauthenticated \
  --port=8000 --cpu=1 --memory=1Gi --concurrency=8 \
  --startup-probe=httpGet.path=/health,httpGet.port=8000,initialDelaySeconds=0,periodSeconds=5,timeoutSeconds=3,failureThreshold=6 \
  --min-instances=0 --max-instances=2 --timeout=30s
gcloud run services describe "$SERVICE" --project="$PROJECT_ID" --region="$REGION" \
  --format='value(status.url)'
```

Cloud Run requires the ingress process to listen on the injected `PORT`
and all interfaces; `serve.py` honors that contract. The Docker health
check is for local Docker and ECS. Cloud Run uses the explicit HTTP startup
probe on /health in the example above, rather than its default TCP probe.
Uvicorn runs its lifespan initialization before accepting normal requests.

Internal ingress blocks calls from the public internet even if the caller
is authenticated. Test the service from an approved internal source in
the same project/VPC (with the necessary routing/Private Google Access),
using a caller identity granted the Cloud Run Invoker role on this
service. An authenticated local laptop is not automatically an internal
source. On the authorized internal caller, use the service URL and a valid
ID token:

```sh
SERVICE_URL="<URL returned by the service description>"
curl --fail -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  "$SERVICE_URL/health"
```

Use the same header for POST `/predict`; inspect revision status, error
rates and logs in Cloud Run/Cloud Logging. A rollout uses a new image
revision; retain a known-good revision during validation and adjust
traffic only after checking its health. Do not enable anonymous public
access to make a test easier.

**Cost and cleanup:** minimum zero does not ensure a free service.
Requests, build/image storage, logs and networking can incur charges.
Maximum instance count limits scaling, not total spend. Use a dedicated
sandbox with budget alerts. Delete the dedicated service after testing,
then remove image tags/storage only after verifying no other revision or
service references them.

```sh
gcloud run services delete "$SERVICE" --project="$PROJECT_ID" --region="$REGION"
# Only for a dedicated experiment repository after confirming it contains no shared images:
gcloud artifacts repositories delete "$ARTIFACT_REPO" --project="$PROJECT_ID" \
  --location="$REGION"
```

Official references: [Cloud Run deployment](https://docs.cloud.google.com/run/docs/deploying),
[container runtime contract](https://docs.cloud.google.com/run/docs/container-contract),
[container health checks](https://docs.cloud.google.com/run/docs/configuring/healthchecks),
[private ingress](https://docs.cloud.google.com/run/docs/securing/ingress),
[service identity](https://docs.cloud.google.com/run/docs/configuring/services/service-identity),
[Artifact Registry push](https://docs.cloud.google.com/artifact-registry/docs/docker/pushing-and-pulling),
[Cloud Run pricing](https://cloud.google.com/run/pricing).

## Interview walkthrough

- Explain why the model is trained/evaluated during the build, why the
  pipeline is immutable per release, and how a versioned image permits
  reproducible rollbacks.
- Distinguish the image repository from the running container; ECR/ECS and
  Artifact Registry/Cloud Run provide corresponding functions with
  different networking and scaling modes.
- Explain task execution role versus task role, and deployer identity
  versus runtime service account. This inference process needs no cloud
  SDK permissions or stored credentials.
- Explain readiness versus merely having an open TCP port. The Docker
  health check checks `/health`; ECS task health is explicitly configured.
- Explain tradeoffs: ECS lets you control private subnets and persistent
  desired capacity; Cloud Run can autoscale to zero. Neither guarantees
  low cost or production performance without measurement.
- Demonstrate the same payload through local FastAPI, run regression
  tests, and report the actual held-out model metrics. State clearly that
  these deployment recipes were prepared, not deployed or load tested.
