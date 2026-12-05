#!/usr/bin/env bash
# Back up the games database (human games, leaderboard, shadow and quality stats) to S3.
# Runs nightly from the barahai-backup systemd timer, and on demand from the Ops workflow.
#
# Uses SQLite's online backup API inside the api container, so the copy is
# consistent even while games are being recorded. The bucket is versioned with a
# lifecycle rule (see infra/aws.yaml), so older backups are kept for a while.
set -euo pipefail

cd "$(dirname "$0")/.."
BUCKET=$(cat /opt/barahai/backup-bucket)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

docker compose exec -T api python - <<'EOF'
import sqlite3
src = sqlite3.connect("/data/games.db")
dst = sqlite3.connect("/data/backup.db")
src.backup(dst)
dst.close()
print("games:", src.execute("SELECT COUNT(*) FROM games").fetchone()[0])
EOF
docker compose cp api:/data/backup.db "$TMP/games.db"
docker compose exec -T api rm -f /data/backup.db
gzip -9 "$TMP/games.db"

aws s3 cp --only-show-errors "$TMP/games.db.gz" "s3://$BUCKET/games/games-$STAMP.db.gz"
aws s3 cp --only-show-errors "$TMP/games.db.gz" "s3://$BUCKET/games/latest.db.gz"
echo "backup uploaded: s3://$BUCKET/games/games-$STAMP.db.gz ($(stat -c %s "$TMP/games.db.gz") bytes)"
