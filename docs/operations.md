# Operations and development

[Home](../README.md) · English | [中文](operations.zh-CN.md)

Container installations use [Compose operations](../deployment/compose/README.md#scheduling-restart-and-updates). The commands below describe native/source installations; run CLI equivalents with `docker compose exec app python -m kb_pipeline` inside the application container.

Commands below assume the repository root unless a `cd` command says otherwise.
`kb` refers to `app/.venv/bin/kb`; the package also installs a `carrel` alias.

## Console

The console provides three main views:

| View | Controls |
|---|---|
| Settings | Chunking, graph settings, model selection, rebuild policy, and processing actions |
| Files | Parse status, chunk counts, errors, retries, chunk previews, and job timelines |
| Graph | Current entities and relationships, type filters, and merge records |

The top bar provides the model registry, service health and controls, and the
language switch. Saving settings only stores configuration. Use full re-parse
after changing chunking; parser version changes can requeue affected files
automatically on the next scan.

**Re-parse** and **Re-parse all** call the document parser and VLM again, including table review, replace their cached output, and replace each file’s active chunks and retrieval indexes. Normal incremental parsing still reuses caches. Automatic retries reuse work completed during the same task.

Disabling a knowledge base deactivates its indexes and starts its retention
lifecycle. Re-enabling during retention can restore it. Folder rename detection
can retain the same ID; ambiguous matches can be resolved through the console's
adopt action.

Deleting a knowledge base stops its running parse and graph jobs, then removes
its indexes, graph data, state, and caches at once, without the retention
period. The base is shown as being deleted until that finishes. If a store
could not be cleared, the base is shown as not fully deleted and cannot be
re-enabled or adopted; the next nightly maintenance run finishes the deletion,
or you can delete it again. A deletion holds the graph build lock: no graph
build starts while it runs, and a base cannot be deleted while another one is
building its graph.

The console's administrative API lives under `/api` on port 9800. Writes
must come from the console's own origin, and every call needs the token when
`KB_WEB_TOKEN` is set (see
[Configuration](configuration.md#access-and-data-handling)). Request bodies
are defined in [`kb_server/api.py`](../app/kb_server/api.py).

| Route | Purpose |
|---|---|
| `GET /api/overview`, `/api/health`, `/api/limits` | Sidebar state, service health, chunking limits of the embedding model |
| `POST /api/enroll`; `POST /api/kbs/{kb_id}/adopt`, `unenroll`; `DELETE /api/kbs/{kb_id}` | Enable a folder, adopt a renamed one, disable or delete a base |
| `GET` / `PUT /api/kbs/{kb_id}/config` | Read and save the per-base settings |
| `POST /api/kbs/{kb_id}/parse_now`, `reparse` | Queue new files, re-parse everything |
| `GET /api/kbs/{kb_id}/files`, `files/{file_id}/chunks` | File states, one file's chunks |
| `POST /api/kbs/{kb_id}/graph_schema`, `graph_build`, `graph_append`, `graph_pause`; `DELETE /api/kbs/{kb_id}/graph` | Extract labels, build, append, pause, delete the graph |
| `GET /api/kbs/{kb_id}/graph_preview`, `graph_merges`, `graph_corpus` | Current graph, merge records, corpus size |
| `GET /api/jobs/{job_id}`; `POST /api/jobs/{job_id}/cancel`, `/api/files/retry` | One job and its timeline, cancel, retry |
| `GET` / `POST /api/llms`; `DELETE /api/llms/{name}` | Model registry (keys are write-only) |
| `POST /api/services/{key}/restart`, `restart_all`, `stop_all` | Service controls for the rows in `KB_CONSOLE_SERVICES` |

In **System settings → LLM → Edit**, you can change the display name while keeping the same Model ID and knowledge-base selections. In the registry API, `GET /api/llms` returns the stable key in `name` and the label in `display_name`. To rename, send the stable key in `original_name` and the new label in `name` along with the other settings. To create a new entry, send `original_name: null`.

Label extraction starts with `POST /api/kbs/{kb_id}/graph_schema` (202),
returns a task ID, and runs in the background. Read its status with `GET` on
the same route; cancel with `POST .../graph_schema/cancel` and `task_id`.
Upload LinkML YAML with `POST .../graph_schema/upload?adopt=true` and download
a version with `GET .../graph_schema/{version_id}/linkml`.

Deleting a graph clears its label schemas and graph outputs while retaining
parsed files, RAG indexes, and library correction rules. Deleting the library
also removes its correction file. State backups include correction YAML files.

## Deployment and services

For an existing 0.2 installation, follow the [0.3.0 upgrade steps](releases/0.3.0.md).

| Command | Effect |
|---|---|
| `./deploy.sh --build` | Build and start Compose services; keep existing configuration and data |
| `./deploy.sh detect` | Report the host platform and available NVIDIA devices |
| `./deploy.sh --cpu` | Request the CPU parser setup |
| `./deploy.sh --standard` | Select Qdrant, OpenSearch and Neo4j for a new deployment |
| `./deploy.sh --light` | Select embedded LanceDB and DuckDB for a new deployment |
| `./deploy.sh --with-pdf-images` | Install optional PDF original-image support |
| `./deploy.sh status` | Inspect Compose containers |
| `./deploy.sh down` | Stop/remove Compose containers while keeping data; application systemd units are separate |

For native Linux systemd installations:

```bash
systemctl --user list-timers 'carrel-*'
journalctl --user -u carrel-worker -f
journalctl --user -u carrel-graph-rebuild --since -3h
journalctl --user -u carrel-web --since -5min
```

The [systemd guide](../deployment/systemd/README.md) covers installation,
lingering, unit templates, and manual scheduling on hosts without systemd.
The [Compose guide](../deployment/compose/README.md) covers backend selection,
MinerU assets, data mounts, memory settings, and container logs.

## Scheduled tasks

| Unit | Schedule after activation | Purpose |
|---|---|---|
| `carrel-scan.timer` | 30 seconds, then every minute | Scan and queue file changes |
| `carrel-worker.timer` | 1 minute, then every 5 minutes | Process queued ingestion work |
| `carrel-graph-rebuild.timer` | 10 minutes, then every 2 hours | Incremental graph updates or policy-triggered rebuilds |
| `carrel-qdrant-gc.timer` | 30 minutes, then every 24 hours | `kb cleanup backup` (see below), then `kb cleanup parse-assets-gc`, then `cleanup graph-gc`: inactive index points past retention with their chunk rows and parse assets, files deleted longer ago than the undo window, old job rows, disabled libraries past retention and unfinished deletions; graph versions beyond the active one plus N-1 (`GRAPH_GC_KEEP_VERSIONS`, regardless of age, the same rule a finished build applies) |
| `carrel-cache-weekly.timer` | 1 hour, then every 7 days | Rotate project caches; drop cached picture descriptions and visual vectors that no picture in the parse cache refers to any more |
| `carrel-logs-monthly.timer` | 2 hours, then every 30 days | Rotate logs |

The console and search API run as persistent services. Under memory pressure
the batch units are killed before them (`OOMScoreAdjust` 200 against 100).
Timers use relative intervals rather than calendar times. Maintenance can defer
while ingestion, graph building, or synchronization is active. Repeated
deferrals produce exit 75 and a visible failed-unit state; see
`scripts/lib/kb-maint-defer.sh` and the [systemd guide](../deployment/systemd/README.md#busy-yield).

A full graph build stopped by a machine shutdown, reboot or power loss is
picked up again by the scheduled graph check (`check-rebuild --execute`). When
that round is not due for a full rebuild anyway, it resumes the same version,
skipping finished phases and reusing cached extraction, at most twice. While the
first build has never finished, or when the rebuild policy is due, the round
starts a new version instead: no phases are skipped, and cached extraction is
still reused as long as the graph settings are unchanged.

When a build receives a stop signal it records whether systemd was shutting
down; a build killed outright is recognised by having started before the
current boot, and the scan marks builds that die while the machine stays up as
dead within a minute, so those are not resumed. Builds stopped by a person
(console pause or switch-off, Ctrl-C, `kill`, `systemctl stop`), OOM kills,
builds run with `kb graph build --no-activate-aliases`, builds started before
upgrading to this version, versions superseded by a rollback, and builds whose
graph settings have changed since (models, labels, predicates, language, unit
size, the embedding model, or prompts changed by an upgrade) are left to the
console: **Resume build** while the cache can still be reused, otherwise
**Build / rebuild now**, which starts a new version. A host that does not
schedule the graph check never resumes on its own, and outside Linux no stop is
attributed to a shutdown.

`kb graph check-rebuild` without `--execute` reports `would_resume` (version and
attempts so far) for a build the next round would try to resume, or
`resume_declined` with `attempts_exhausted` once the limit is reached. It does
not look at models or the settings fingerprint, so the executing round may still
decline the build (`config_changed`) or skip it (`build_skipped`). To keep a
knowledge base's scheduled builds from running, use **Pause build** while it is
building or turn **Enable knowledge graph** off and save; stopping
`carrel-graph-rebuild.service` only ends the current round, and the timer starts
the next one as usual.

Maintenance covers project data by default. Set `KB_HOST_HOUSEKEEPING=1` to
also clear user-level uv/pip caches and prune Docker caches.

### Backup and restore

The nightly backup keeps what cannot be recomputed: the state database
(library configuration, model registry, extraction and fact caches), the
pipeline env file, the compose `.env` and the evaluation sets under
`runtime/eval`, as plain copies in `backups/state/<stamp>/` with the newest
`KB_BACKUP_KEEP` (7) kept. Vectors, indexes, graphs and the parse cache are
rebuilt from the mirror. To restore, stop the scheduler and application services,
restore the env files and `runtime/state/kb-pipeline.db`, and start the storage
services. Before resuming normal work, run the following with the restored env:

```bash
kb scan --repair-indexes --no-detect-deletes --dry-run
kb scan --repair-indexes --no-detect-deletes
kb worker --once --max-jobs 100000
kb status
kb fts rebuild
kb graph build
```

`--repair-indexes` checks every published chunk against the storage backend and
queues ordinary parsing for documents whose index is missing or incomplete. A
storage connection error stops verification; it does not schedule a rebuild.
Finish pending parsing before running this check. Keyword rebuilding follows
successful ingestion; `graph build` rebuilds the enabled graphs. Resume the
scheduler after verification and a source readback succeed.

MinerU output can be reused when the parse cache, source bytes and parser settings
match. Embeddings are generated again for restored indexes. Graph extraction can
reuse matching entries from the restored state database; new or changed units
still call the configured model. **Reparse entire library** explicitly refreshes
parse caches; it is not required for this recovery workflow.


## CLI reference

Run `app/.venv/bin/kb --help` and each subcommand's `--help` for arguments.

| Command group | Purpose |
|---|---|
| `config`, `status`, `health` | Effective configuration, queues, and service status |
| `init-db` | Initialize the state database |
| `scan [--source kb_NNN] [--requeue-failed] [--rehash]` | Scan enabled folders and queue work; re-queue failed files; re-hash instead of trusting mtime |
| `worker --once [--max-jobs N] [--max-seconds S]` | Run a bounded ingestion pass (never start one next to the systemd worker) |
| `qdrant ensure-collections`, `ensure-graph-collections` | Create missing collections |
| `fts init/status/rebuild/sync-doc/search` | Keyword index administration |
| `graph build/append/check-rebuild [--execute] [--force-full]` | Full build, incremental append, policy check (what the timer runs) |
| `graph adopt-current/rollback/neo4j-import/neo4j-status/neo4j-delete [--graph-version V]` | Graph version baseline, rollback to a kept earlier version, and Neo4j projection |
| `graph query/factcheck/status` | Graph inspection and evaluation |
| `search eval/make-set` | Retrieval evaluation and question-set preparation |
| `cleanup status/weekly/monthly/parse-assets-gc/graph-gc/backup [--dry-run]` | Maintenance status, the cleanups the timers run and the nightly backup |
| `cleanup qdrant-gc/qdrant-graph-gc/neo4j-graph-gc [--dry-run]` | Manual tools: `qdrant-gc` deletes expired inactive points only; the other two prune graph versions by age (the two graph retention-days keys) |
| `reset --source kb_NNN [--all] --yes` | Wipe one base's state, caches and indexes and recreate its collection |

When systemd manages the worker, trigger its unit to run an ingestion pass. For example, using an actual knowledge-base ID:

```bash
app/.venv/bin/kb scan --source kb_001
systemctl --user start --no-block carrel-worker.service
```

`reset` without `--yes` prints a plan. Review that plan and its library scope
before confirming; use the console's re-parse action when a full reset is not
needed. Normal deployment preserves existing library data.

## Troubleshooting

Start with `./deploy.sh status`, `app/.venv/bin/kb status`, and the relevant
service logs. The console health API is `/api/health`; include the console
token if configured. `app/.venv/bin/kb graph status` reports graph versions
and build state.

| Symptom | Check |
|---|---|
| Files stay queued | `KB_PARSE_ENABLED`, worker logs, active locks, and whether model endpoints are configured and reachable. A job that cannot connect to a service it needs, such as the parser or a model endpoint, returns to the queue without using up a retry and waits twice as long each time; after `KB_JOB_MAX_RETRIES` such rounds it fails like any other error |
| A deleted base shows as not fully deleted | A store could not be cleared: check Qdrant, OpenSearch, and Neo4j, then delete it again or let the nightly maintenance finish it |
| Graph build reports an existing lock | Check for an active build; the flock is released when its process exits |
| Maintenance exits with 75 | Consecutive deferrals because the system is busy; inspect ingestion, graph, sync, and Qdrant status |
| Image processing fails | Check the image-description endpoint and, if enabled, the visual embedding endpoint separately |
| Unexpected parser backend | `docker logs carrel-mineru` and `MINERU_BACKEND_POLICY` in the Compose environment |
| Search returns weak or diagnostic results | Inspect `retrieval_summary`, source status, routing, and available channels before changing thresholds |
| Neo4j projection needs rebuilding | Check logs and backups first; `kb graph neo4j-import` can project the current graph after the service is available |

For store recovery, preserve the state database and relevant runtime data
before rebuilding indexes or projections.

If turning off a graph reports a queue warning, the setting was saved. Keep the graph off and wait for the queued build to finish. To retry cancellation once the queue is writable, send `PUT /api/kbs/{kb_id}/config` to the console again with `{"graph_enabled":false}`, substituting the library ID. An empty `warnings` array confirms that the cancellation check completed. After refresh, the console disables **Save configuration** for a graph that is off. Re-enabling before dispatch can let the old request run.

If a closed library's candidate directory stayed read-only through both cancellation and the worker's retry, restore write access first. While the library is still closed, retry `kb graph build --source <kb_id> --candidate --graph-version <original_version>` using the exact identifiers from the failed request. A closed library produces `unknown source '<kb_id>'; available:`. This message confirms the source is unavailable. In the same command output, look for `[graph] candidate request withdrawn: <kb_id> <original_version>` to confirm withdrawal before reopening the library and submitting the same correction ID.

## Development and tests

The application image installs the pinned sets in `app/requirements.lock` and
`app/requirements-light.lock`. For local development, use
`app/.venv/bin/pip install -r app/requirements.lock -r app/requirements-light.lock -e 'app[light]'`.
Install `app/requirements-pdf-images.lock` for the optional PDF image tests. After a dependency
change, regenerate the lock from a virtual environment you have tested with
`app/.venv/bin/python scripts/kb-lock-deps.py app/pyproject.toml --output app/requirements.lock`.
After installing the application and test dependencies:

```bash
cd app
.venv/bin/python -m pytest -q
```

Regression tests use service stubs and temporary data; the suite can run
without live containers. Some checks skip when optional dependencies or
installed systemd units are absent. Retrieval evaluation against a real
deployment is a separate step, described in [Retrieval](retrieval.md#evaluate-retrieval).
See [Test scope](testing.md) for the shared contracts, platform-specific
checks, frontend runtime requirements, and private-deployment comparisons.

- When parser output changes, update its profile/version in
  `parsers/common.py` so affected documents can be reprocessed.
- Console strings belong in the `static/i18n.js` language dictionary. File names
  and entity names retain their source language.
- Static frontend edits need no service restart. Python changes require
  restarting the affected application service. Check active work first: a
  label extraction running inside the console is lost, and a knowledge-base
  deletion is interrupted until the nightly maintenance finishes it.
- After editing systemd templates, run `./scripts/install-systemd.sh --check`
  to inspect differences, then reinstall the units as needed.
- Use synthetic regression fixtures and keep runtime data and credentials
  outside the source tree.
  `app/tests/test_deployment.py` includes repository privacy checks, with
  machine-specific patterns stored outside the repository.
