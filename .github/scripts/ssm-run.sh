#!/usr/bin/env bash
# Run a shell command on the EC2 instance through SSM Run Command and wait for it.
#   ssm-run.sh <instance id> <comment> <command>
# Prints the command's output and exits non-zero unless it succeeded.
set -euo pipefail

INSTANCE="$1" COMMENT="$2" COMMAND="$3"
PARAMS=$(python3 -c 'import json, sys; print(json.dumps({"commands": [sys.argv[1]], "executionTimeout": ["1200"]}))' "$COMMAND")
CMD_ID=$(aws ssm send-command --instance-ids "$INSTANCE" --document-name AWS-RunShellScript \
  --comment "$COMMENT" --parameters "$PARAMS" --query Command.CommandId --output text)
echo "SSM command: $CMD_ID"
STATUS=Pending
for _ in $(seq 1 120); do
  STATUS=$(aws ssm get-command-invocation --command-id "$CMD_ID" --instance-id "$INSTANCE" \
    --query Status --output text 2>/dev/null || echo Pending)
  case "$STATUS" in Pending|InProgress|Delayed) sleep 10 ;; *) break ;; esac
done
aws ssm get-command-invocation --command-id "$CMD_ID" --instance-id "$INSTANCE" \
  --query '[StandardOutputContent, StandardErrorContent]' --output text
echo "Status: $STATUS"
test "$STATUS" = "Success"
