"""Render the ECS task template to stdout. No AWS API or cloud credentials used."""

import argparse
import json
from pathlib import Path


TEMPLATE = Path(__file__).with_name("ecs-task.template.json")


def render(image_uri, execution_role_arn, region, log_group):
    substitutions = {
        "${IMAGE_URI}": image_uri,
        "${EXECUTION_ROLE_ARN}": execution_role_arn,
        "${AWS_REGION}": region,
        "${LOG_GROUP}": log_group,
    }
    if any(not value.strip() or "${" in value for value in substitutions.values()):
        raise ValueError("All template arguments must contain real, non-empty values.")

    def replace(node):
        if isinstance(node, dict):
            return {key: replace(value) for key, value in node.items()}
        if isinstance(node, list):
            return [replace(value) for value in node]
        if isinstance(node, str):
            return substitutions.get(node, node)
        return node

    data = replace(json.loads(TEMPLATE.read_text(encoding="utf-8")))
    if "${" in json.dumps(data):
        raise ValueError("Task definition has unresolved placeholders.")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--execution-role", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--log-group", required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.image, args.execution_role, args.region, args.log_group), indent=2))
