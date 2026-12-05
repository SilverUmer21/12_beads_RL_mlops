# Disaster recovery

What is backed up, how to restore it, and the results of the recovery drills on the live server.

## What is backed up

| What | Where | How often | Kept |
|---|---|---|---|
| Games database (`/data/games.db`) | S3 backup bucket, `games/` (versioned, private) | Every night at 02:00 UTC (systemd timer, `deploy/backup.sh`) | 90 days |
| The server's whole disk | EBS snapshots (Data Lifecycle Manager) | Every day at 03:00 UTC | 7 snapshots |
| Data and models | DVC remote in S3 | On every `dvc push` | Every version |
| Container images | ECR, tagged by commit | On every deploy | Every version |
| Code and pipeline | GitHub | On every push | Every version |
| AWS setup | `infra/aws.yaml` (CloudFormation) | On every change | Every version |

The database backup uses SQLite's online backup API, so the API keeps serving while it is copied.

## Targets

* **RPO** (data that can be lost): at most one day of recorded games, the time between nightly backups.
  Models, images, code and infrastructure lose nothing: every version is stored.
* **RTO** (time the site is down while restoring the database): **18 seconds**, measured below.

## How to recover

| Problem | What to do |
|---|---|
| A deploy fails (containers do not start) | Nothing: `rollout.sh` puts the previous image back by itself. |
| A deploy starts but the site does not answer | Nothing: the Deploy workflow runs `rollout.sh rollback`. |
| A release is bad but healthy | Actions > Ops > `rollback`. |
| The games database is lost or damaged | Actions > Ops > `restore-drill` restores the latest backup. A specific one: `bash deploy/restore.sh games-<time>` on the server through SSM. |
| The server's disk is lost | Create a volume from the latest EBS snapshot and attach it, or update the stack to build a new server, then deploy and restore the database. |

## Drill results (2026-12-05)

Both drills ran on the live server through the Ops workflow (Actions > Ops > Run workflow).

**Restore drill.** Back up the database, then restore that backup into the live server.

```
backup uploaded: s3://<backup bucket>/games/games-20261205T132643Z.db.gz (2261 bytes)
restored latest: 16 games served, downtime 18 s
```

All 16 recorded games were back after the restore. The site was down for 18 seconds.

**Rollback drill.** Deploy an image tag that does not exist and check that the site stays up.

```
deploying .../barahai-api:drill-image-that-does-not-exist (previous: .../barahai-api:6221620)
!!! deploy of .../barahai-api:drill-image-that-does-not-exist failed (exit 1)
!!! rolling back to .../barahai-api:6221620
rollback complete: .../barahai-api:6221620 is serving
bad deploy failed and was rolled back, as intended
```

After the drill `/api/health` answered `{"status":"ok","models":{"champion":"3","shadow":"2"}}`.
