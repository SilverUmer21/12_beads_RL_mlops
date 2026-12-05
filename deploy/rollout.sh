#!/usr/bin/env bash
# Runs on the EC2 instance (started by the Deploy and Ops workflows through SSM).
#
#   rollout.sh deploy <image> <site address> <aws region> [backup bucket]
#   rollout.sh rollback <aws region>
#
# deploy:   log in to ECR with the instance role, write .env, pull the new image
#           and restart the stack, waiting until every container is healthy.
#           If anything fails, roll back automatically to the image that was
#           running before, so a bad release never stays live.
# rollback: go back to the previous image (used when the post-deploy health
#           check from outside fails).
#
# State kept in /opt/barahai: current-image, previous-image, backup-bucket.
set -euo pipefail

STATE=/opt/barahai
cd "$(dirname "$0")/.."

login() {  # <image> <region>
  aws ecr get-login-password --region "$2" | docker login --username AWS --password-stdin "${1%%/*}" > /dev/null
}

write_env() {  # <image> <site>
  if [ ! -f "$STATE/grafana-password" ]; then
    head -c 18 /dev/urandom | base64 | tr -d '/+=' > "$STATE/grafana-password"
    chmod 600 "$STATE/grafana-password"
  fi
  cat > .env <<EOF
API_IMAGE=$1
SITE_ADDRESS=$2
GRAFANA_ADMIN_PASSWORD=$(cat "$STATE/grafana-password")
EOF
}

start() {
  docker compose --profile monitoring up -d --wait --remove-orphans
}

show_failure() {
  echo "--- containers and recent logs:"
  docker compose --profile monitoring ps -a || true
  docker compose --profile monitoring logs --tail 40 api caddy || true
}

install_backup_timer() {  # <bucket>
  echo "$1" > "$STATE/backup-bucket"
  install -m 644 deploy/systemd/barahai-backup.service /etc/systemd/system/barahai-backup.service
  install -m 644 deploy/systemd/barahai-backup.timer /etc/systemd/system/barahai-backup.timer
  systemctl daemon-reload
  systemctl enable --now barahai-backup.timer > /dev/null
}

site_of_env() { grep '^SITE_ADDRESS=' .env 2>/dev/null | cut -d= -f2- || true; }

# The error handler runs when the script exits, so the deploy's settings are globals.
IMAGE="" SITE="" REGION="" PREVIOUS=""

rollback_on_error() {
  local rc=$?
  trap - EXIT
  [ "$rc" -eq 0 ] && return 0
  echo "!!! deploy of $IMAGE failed (exit $rc)"
  show_failure
  if [ -n "$PREVIOUS" ] && [ "$PREVIOUS" != "$IMAGE" ]; then
    echo "!!! rolling back to $PREVIOUS"
    write_env "$PREVIOUS" "$SITE"
    if login "$PREVIOUS" "$REGION" && start; then
      echo "rollback complete: $PREVIOUS is serving"
    else
      echo "!!! rollback failed too"
    fi
  fi
  exit "$rc"
}

deploy() {
  IMAGE="$1" SITE="$2" REGION="$3"
  local bucket="${4:-}"
  PREVIOUS=$(cat "$STATE/current-image" 2>/dev/null || grep '^API_IMAGE=' .env 2>/dev/null | cut -d= -f2- || true)
  echo "deploying $IMAGE (previous: ${PREVIOUS:-none})"
  trap rollback_on_error EXIT

  login "$IMAGE" "$REGION"
  write_env "$IMAGE" "$SITE"
  docker compose --profile monitoring pull --quiet
  start

  trap - EXIT
  if [ -n "$PREVIOUS" ] && [ "$PREVIOUS" != "$IMAGE" ]; then echo "$PREVIOUS" > "$STATE/previous-image"; fi
  echo "$IMAGE" > "$STATE/current-image"
  if [ -n "$bucket" ]; then install_backup_timer "$bucket"; fi
  docker image prune -af --filter "until=72h" > /dev/null
  docker compose ps
  echo "deploy complete: $IMAGE"
}

rollback() {
  local region="$1"
  local previous current
  previous=$(cat "$STATE/previous-image" 2>/dev/null || true)
  current=$(cat "$STATE/current-image" 2>/dev/null || true)
  [ -n "$previous" ] || { echo "no previous image recorded"; exit 1; }
  echo "rolling back from ${current:-unknown} to $previous"
  login "$previous" "$region"
  write_env "$previous" "$(site_of_env)"
  start || { show_failure; exit 1; }
  echo "$current" > "$STATE/previous-image"
  echo "$previous" > "$STATE/current-image"
  echo "rollback complete: $previous is serving"
}

case "${1:-}" in
  deploy) shift; deploy "$@" ;;
  rollback) shift; rollback "$@" ;;
  *) echo "usage: rollout.sh deploy <image> <site> <region> [bucket] | rollback <region>"; exit 2 ;;
esac
