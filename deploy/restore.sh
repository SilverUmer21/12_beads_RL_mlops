#!/usr/bin/env bash
# Restore the games database from an S3 backup and report how long it took.
#
#   restore.sh [backup name]      default: latest  (e.g. games-20261205T020000Z)
#
# Steps: download, stop the api, replace /data/games.db, start the api, wait for
# it to be healthy, and print the number of games now served.
set -euo pipefail

cd "$(dirname "$0")/.."
BUCKET=$(cat /opt/barahai/backup-bucket)
NAME="${1:-latest}"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
T0=$(date +%s)

aws s3 cp --only-show-errors "s3://$BUCKET/games/$NAME.db.gz" "$TMP/games.db.gz"
gunzip "$TMP/games.db.gz"

docker compose stop api
docker compose run --rm --no-deps --user root -v "$TMP:/restore:ro" --entrypoint sh api \
  -c 'cp /restore/games.db /data/games.db && chown 10001:10001 /data/games.db'
docker compose up -d --wait api

GAMES=$(docker compose exec -T api python -c \
  "import sqlite3; print(sqlite3.connect('/data/games.db').execute('SELECT COUNT(*) FROM games').fetchone()[0])")
echo "restored $NAME: $GAMES games served, downtime $(( $(date +%s) - T0 )) s"
