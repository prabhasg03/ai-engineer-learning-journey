# Database migrations — Sourceline

**Source of truth:** `db/migrations/*.sql`. The schema explanation is
[`docs/data-model.md`](../docs/data-model.md). If they disagree, fix both in the same change.

## 1. Rules

- Files are forward-only and named `NNN_lower_snake.sql` (`001_init.sql`).
- Lexical order is execution order. Do not renumber an applied migration.
- Each applied file's SHA-256 (LF-normalised text) is stored in `schema_migrations`.
- Editing an applied migration is forbidden: the runner fails with a checksum mismatch. Add a new
  migration instead.
- The runner takes `pg_advisory_lock(hashtext('sourceline:migrate'))`, so two containers cannot
  migrate concurrently.
- Every pending file is applied and committed atomically. A failure rolls that file back and stops.
- `003_seed_index_state.sql` creates exactly one `index_state` row with `status='building'`.
  `/v1/ready` returns `503 index_not_ready` until ingestion marks it `ready`.

## 2. Commands

### Docker Compose (reviewer path)

```bash
docker compose up -d db
docker compose run --rm api python -m sourceline.migrate
```

### Local Python

```bash
python -m sourceline.migrate
python -m sourceline.migrate --dry-run
python -m sourceline.migrate --database-url postgresql://sourceline:sourceline@127.0.0.1:55432/sourceline
```

The command prints a JSON report:

```json
{
  "applied": ["001_init", "002_indexes", "003_seed_index_state"],
  "skipped": [],
  "pending": [],
  "current": "003_seed_index_state",
  "dry_run": false
}
```

Re-running on an up-to-date database prints `applied: []` and the same `current`.

## 3. Verification

After migration, confirm the extension and index:

```sql
SELECT extversion FROM pg_extension WHERE extname = 'vector';
SELECT indexname FROM pg_indexes WHERE tablename = 'chunks';
SELECT singleton, status, profile_key FROM index_state;
```

`index_state` must contain exactly one row.

## 4. Rollback

The schema is forward-only. To undo a change in development, recreate the disposable database and
re-apply. In a deployed environment, take a backup, write a new compensating migration, and record the
action in the runbook. Never edit a file that is already in `schema_migrations`.
