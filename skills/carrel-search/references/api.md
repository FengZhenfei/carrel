# API and configuration

This file describes the calling conventions of the Carrel search service (`app/kb_search`) and of the bundled client; the server code is the authority on the API.

## Connection

Requires Python 3.9+ and the ability to reach port 9810 at the chosen address from this machine. The client uses only the standard library; it does not call SSH, does not scan configuration directories for keys, does not install dependencies and does not modify the server.

The default address is `http://127.0.0.1:9810`. When the service runs on another machine, replace the address with a host name that can reach it, or its name on a private network (Tailscale, for example), and confirm that port 9810 is reachable; the client does not switch or merge addresses on its own.

Environment variables can be used directly: `CARREL_SEARCH_BASE_URL` sets the address and `CARREL_SEARCH_TOKEN` the token; without the latter, `KB_SEARCH_TOKEN` is read. A real token must never be written into the skill, a question, command arguments or result files.

An optional JSON config is shown in [config.example.json](config.example.json). Point to it with `--config /absolute/path/config.json` or set `CARREL_SEARCH_CONFIG`; when neither is given, `~/.config/carrel-search/config.json` is tried. The example contains no real token. The config may add `token_file`, pointing to a file that holds the token separately; environment variables take precedence. The script never generates a config or reads keys on the server.

`work_dir` in the config (or `CARREL_SEARCH_WORK_DIR`) is where complete responses and fetched pictures are kept; without it the client uses `carrel-search/` under the system temporary directory, created for the current user only. Files older than a day are removed on the next call.

`page_bytes` in the config (or `CARREL_SEARCH_PAGE_BYTES`) is the size limit of one printed output, 28000 bytes by default. Agent harnesses show a command's output inline only up to a limit and beyond it save the output to a file with a short preview, which costs the agent further steps; the default stays below a limit of 30000 bytes, counted in UTF-8. Where the harness's limit has been raised, raise `page_bytes` with it: a page then holds more and a long document takes fewer pages.

Check the connection with `python3 "$SKILL_DIR/scripts/carrel_search.py" health` (optionally with `--base-url`). Authentication still uses the separately stored token.

The command-level `--base-url` takes precedence over the environment and the config; `--timeout` overrides the config, defaulting to 60 seconds with no automatic retries. Global arguments go before the subcommand. 401/403 means the authentication must be fixed and a connection error means reachability must be checked; 503 means the service could not reach its own retrieval back ends (or its state database was busy) and the request can be retried later. None of these should be read as the knowledge base having no content.

The service bounds each search by its request budget (`KB_SEARCH_REQUEST_BUDGET`, 45 seconds by default), below the client's default timeout; keep `--timeout` above the budget. When time runs short the service still answers, skipping the later stages (widening, reranking, neighbouring context, subject neighbourhoods) and listing them under "gaps in this retrieval".

Below, `$SKILL_DIR` is the actual skill directory.

## Commands

| Command | HTTP | Purpose and arguments |
|---|---|---|
| `health` | GET `/health` | Status of the service and its listed dependencies, no token needed; does not prove every branch is healthy |
| `catalog` | GET `/catalog` | Current knowledge base names, IDs, domains, document samples and graph availability, plus graph type, relationship, subject and time-coverage overviews; not required before every query |
| `docs` | POST `/docs` | Registered documents and parse state. `--kb`, optional `--name` (path substring), `--dir` (prefix), `--limit 1..2000`, `--offset`, `--include-deleted`. Use D references with `search --in-doc` or `grep --in-doc` |
| `grep` | POST `/grep` | Locate phrases. `--kb` or `--in-doc`; repeat `--phrase` up to eight times; `--field body/title/visual`, `--rel-path`, `--limit 0..200` (eight snippets per phrase by default), `--history`, `--as-of`. Read G references with `context --ref` |
| `search` | POST `/search` | Retrieval. `--question` (required, at most 2000 characters), `--kb` (repeatable; without it the service routes), `--top-k 1..50`, `--block-type` (repeatable, a soft preference), `--in-doc <ref>` (repeatable; search only inside the document of that source; without `--kb` the knowledge base follows the document, and with `--kb` given and the document outside it the command fails), `--rel-path` (repeatable; a hard filter; the path inside the knowledge base, sub-folders included: the path on a source line without the knowledge base folder at its start, so for a source line naming `KB/folder/file.pdf` write `folder/file.pdf`; `catalog` lists bare file names, not paths; when no document matches, the result says so at the top), `--image file` (search by picture), `--no-context` (no neighbouring chunks), `--explain` |
| `context` | POST `/context` | Read back a range of original text from the same version of a document. `--ref <ref>` (S, G, F or N) with `--before` / `--after` (1 chunk each by default; a stitched hit is read over its whole range), or `--whole` for the whole document; at most 300 chunks per command, a range of more than 60 being read in several requests and merged by the client |
| `image` | GET `/image/{kb_id}/{point_id}` | The original picture, saved to the work directory; the path is printed. `--ref <ref>` |
| `crop` | POST `/crop` | Deterministic crop of the original picture. `--ref <ref> --bbox x0,y0,x1,y1`, optionally `--pad 0..200` |
| `neighbors` | POST `/graph/neighbors` | One-hop relations of an entity. `--ref <ref>`, or `--kb` with `--entity name` / `--entity-id`; `--type` (repeatable, only these predicates), `--direction both/out/in`, `--limit 1..100` (20 by default) |
| `entities` | POST `/graph/entities` | Entities by type / upper class / name. `--kb`, `--type` (repeatable, includes subtypes), `--upper` (repeatable: agent/entity/part/property/process/event/concept/document), `--kind instance/class/all`, `--name`, `--limit 1..200` (50 by default), `--offset` |
| `facts` | POST `/graph/facts` | Qualified facts by subject / property / document / conflict. `--ref <ref>`, or `--kb` with `--subject` / `--subject-id`; `--property`, `--match auto/exact/contains`, `--in-doc <ref>` / `--rel-path`, `--conflict-only`, `--limit`, `--offset`; at least one of subject, property, document or conflict-only |
| `schema` | POST `/graph/schema` | `--kb`, optional `--format json/yaml`, `--version`; type inheritance, identity scope, and relation definitions |
| `stats` | POST `/graph/stats` | `--kb`; graph coverage and type statistics |
| `show` | — | `show <call id>:<label>` (several at once are fine): the full text of a source or page, every field (JSON) of any other entry, and of sources and pages too with `--json`; `show <call id>` prints the compact view of that call again, page N of it with `--page N` |

`search`, `grep`, `neighbors`, and `facts` accept `--history` (include documents hidden by explicit governance) and `--as-of YYYY-MM-DD` (source time scope; year and month forms use their last day). By default, historical, conflicting and future-dated source claims remain available. Dates do not establish authority or supersession.

Every command also takes `--json` (print the complete response instead of the compact view) and `--output new-file` (save another copy; for pictures, save there instead). `--request file` still passes a JSON request body directly and is rarely needed.

## Compact view and labels

Each JSON command prints a compact view. Its first line reads `call <call id> · <command> · knowledge base · status…` and its last line gives the location of the complete response. The complete response (the service's original response plus the places, file paths and numbers the client adds) is kept, with nothing dropped, in `<call id>.json` in the work directory; it normally need not be read.

The view preserves quality flags and ranking/degradation status, while omitting IDs, scores, debug fields and model-written descriptions; document text is not cut. A view larger than `page_bytes` is paged. An entry is normally kept whole; one that is longer than a page by itself is cut at line ends and continues on the following pages under the same label with "(continued from the previous page)". Every page ends with its number, what the next page is (to be read on, or supplementary) and the command that prints it (`show <call id> --page 2`); the pages are computed from the stored response, with no further request to the service. `show` with several entries is paged the same way, the next page being the same references with `--page 2`. The path of a file is printed in full on the first entry that comes from it and as "same file as S1" plus the entry's own place afterwards; a table header line identical to that of an earlier entry reads "HEADER: same as S3". `show <call id>:<label>` prints an entry as it is stored.

The first page of the compact view of `search` holds every section an answer needs: the hits in rank order, in full, each line ending with which chunk of its document it is and how many chunks the document has; the chunks before and after a hit, following it; then the facts, the pages, the graph leads and the reference files. When the page runs out of room, the hits that do not fit are printed by their opening words and the neighbouring chunks by label only, and their full text goes to the following pages, as the first page says: normally these are lower-ranked sources ("Full text of the other sources", supplementary); when one of the four best hits does not fit, the first page says that the next page must be read before answering. The entity and keyword lines that picture chunks carry for indexing are not printed; source pages that hold only a file name and entity names are not printed; entities and relations that read the same are listed once, twelve of each at most, and `show` prints the others.

The "Reference files" block at the end of a view lists the files its entries come from, one line per file: the path from the knowledge base's top-level folder, then `←` and the labels of the entries from that file. The path is plain text; the client makes no links, since it does not know where, or whether, the user keeps a local copy of the files.

Labels:

| Prefix | What it is | Appears in |
|---|---|---|
| `S` | A source chunk | `search`, `context` |
| `F` | A fact | `search`, `facts` |
| `P` | A compiled page | `search` |
| `E` | An entity | `search`, `entities` |
| `R` | A relation matching the question (for `show` only; it cannot follow `--ref`) | `search` |
| `H` | The one-hop neighbourhood of a subject; `H1.2` is the second relation of the first subject | `search` |
| `N` | A relation returned by a neighbourhood lookup | `neighbors` |
| `D` | A registered document; a scope for `--in-doc` | `docs` |
| `G` | A phrase hit; a versioned chunk for `context --ref` | `grep` |

`docs` confirms file registration and parse state, not semantic coverage. `grep` counts keyword-analyzer phrase matches and checks normalized literal presence only in the returned snippets. Zero hits do not establish semantic absence. Counts reflect current indexed content versions; `--history` includes archived or superseded documents, not old deleted parse versions. A server without the new `time` response is identified in the compact view; use its hits as navigation leads and confirm current evidence with search/context.

What `--ref` takes: `context` / `image` / `crop` need a chunk, so `S` and `G` stand for themselves and `N` and `F` for their first evidence chunk (for a fact, the chunk holding its value comes first when that can be told); `neighbors` / `facts` need an entity, so `E` and `H` stand for themselves and `H1.2` and `N` for the far end of the relation; an `R` names its two ends by title only, without entity IDs, and is no starting point: the error message gives the lookup by name instead. Pointing at the wrong kind is reported as an error. So is a reference to an entry of another knowledge base than the one named with `--kb`: the client neither switches nor widens the scope. Labels are independent per call, which is why a reference carries the call id.

Where an entry comes from (file path and place) is printed in full the first time it appears in a view; later entries from the same place say "same citation as S3", and entries from the same file but another place "same file as S1" followed by their own place.

Left out of the compact view: IDs, scores, metadata of unselected candidates, the model-written descriptions of entities and relations, and the structured extraction fields of pictures. All of them are in the complete response.

## Endpoint details

### Search

The response (visible with `--json` or `show`) has the top-level keys `question/kbs/kb_names/retrieval_summary/sources/specs/pages/entities/relationships/neighborhoods/doc_aggs`.

- `sources[]`: `role=hit` is a hit and carries `accepted` (true only when its branch passed the relevance gate; it does not establish factual correctness); `role=neighbor` is a chunk next to a hit, and `of` says which hit it belongs to. Each carries `n/kb_id/doc_id/rel_path/chunk_index/content_version/point_id/block_type/place/text/token_count`; picture chunks add `visual` (description, text in the picture, extracted facts, confidence, number of conflicts) and stitched ones `stitched` (`chunk_from/chunk_to/pieces[]`).
- `specs[]`: qualified facts. The compact view prints each as "subject · property = value unit @ conditions · time"; `when` summarizes source time; `valid_from/valid_until` are stated bounds, `observed_at` is an explicit observation date, and `observed` is the document date. `time_basis=document` labels the source date. With `time_basis=unknown`, the fact time remains unresolved. Preserve any stated `period_text` and label the document date separately if shown. Also `series_text`, `conflict`, `source_valid/sources_active`, `kinds`, `comparable`, `unit_canonical`, `ref_min/ref_max`, `flag`, `quality` and `confidence`. `source_valid` checks source activity, not human approval. An optional `evidence_conflict` may contain text/extracted readings; the current service does not forward it, so missing readings must not be guessed. `series_text` can include superseded values and has no per-entry quality: the compact view only signals its presence, while the full response retains it. Compare independent facts or source passages. Temporal fields include `status`, `observed` (document date), `superseded_by/superseded_on`, `doc_status` and `source_kind` (`table` or `narrative`). `evidence[]` are the chunks the fact comes from (3 at most, with `doc_id/chunk_index/content_version/place/active`): a fact comes from an extraction unit that may span several chunks, and when the value's wording appears in exactly one of them that chunk comes first with `located=true` and the citation takes its place; otherwise the citation stops at the document.
- `pages[]`: compiled pages, `kind` being `subject` / `timeline` / `source`; `summary` is the overview, and timeline pages and subject pages with series add `text`.
- `entities[]` / `relationships[]`: graph items matching the question (at most 24 each); `description` is a model summary. `entities[]` includes `upper`, `kind` and `scope`; `entities[].id` shares its namespace with the `entity_id` of the graph endpoints. A row of `relationships[]` has the predicate and the titles of its two ends (`source` / `target`) and no direction field: the compact view joins the ends with `—`, and their order says nothing about subject and object; relations with a direction are in `neighborhoods[]` and in the result of `neighbors`.
- `neighborhoods[]`: the one-hop neighbourhood of the subjects, 4 at most by default. Entities the question names come first (a title or alias appearing whole in the question, case and spaces ignored; a name of two or three characters without letters or digits counts only when the entity is also a graph route match), then the graph route's best matches fill up. Each carries `id/title/type/named/relations (total)/facts (count)/predicates (counts per kind)/neighbors`; `neighbors[]` are its eight strongest relations (`type/direction/directed/weight/other{id,title,type,degree}`), one line per far end. These are leads without evidence. A search scoped to documents (`--in-doc`, `--rel-path`) does not carry the block.
- Sources also carry `doc_date` when available, plus `doc_status` and `superseded_by` for non-current documents. Document dates are not necessarily event dates. A later document can describe earlier facts: `as_of` does not exclude passages solely by publication date. `document_after_cutoff` marks such sources, and `text_time_filter: "not_applied"` distinguishes passages from structured fact-time filtering. `/context` accepts the same `as_of` and `history` parameters.
- `retrieval_summary`: `ranking` (text/image method and branch status; fusion scores are ranks, not confidence probabilities), `time` (`mode/day`, excluded documents and non-current sources), `evidence_state` (`accepted` / `diagnostic` / `unranked`), `no_relevant_content`, `degraded`, `routing` (`chosen/weak/widened`), `buckets` and `selection.quota_filled`, `timings_ms`.

`--in-doc` and `--rel-path` are hard filters; `--block-type` is a soft preference. Subjects and dates are not supported filters: write a time range into the question (it is a boost, not a filter, so the dates in the results still need checking).

Image queries use `search --question "<the actual image retrieval question>" --image /absolute/path/query.png`; the script does the base64 encoding. The original image file is limited to 9,000,000 bytes. A file the service cannot read as an image is answered with 422 (send PNG or JPEG). When the image vector cannot be computed, "gaps in this retrieval" lists `visual_query` and the results come from the question text alone. Image-to-image results still need their textual constraints checked; vector similarity must not be assumed to satisfy every combined image-and-text condition.

Image queries keep a shared top-K for text and visual hits. When graph exploration is enabled, the service attaches up to two one-hop subjects with up to two neighbors each after ranking. Named entities take priority, followed by entities mentioned in the first three accepted hits. These leads are available for follow-up. Graph chunks do not enter image-query ranking. Document-scoped queries omit the neighborhood.

### Ranking and temporal scope

With `VISUAL_RERANKER_BASE_URL` configured and `KB_SEARCH_RERANK` enabled, image candidates receive pixel-based scores alongside text reranking. Candidates passing the image gate use the image branch; otherwise matching captions can use text. Queries containing pixels can also retain visual-recall evidence. Each candidate contributes one branch rank to RRF, weighted down when close to that branch's relevance threshold. Missing image scores fall back to text and report degradation; a low image score remains visible alongside the independent evidence supporting the candidate. See the [retrieval guide](../../../docs/retrieval.md#text-and-image-reranking) for budgets and thresholds.

`retrieval_summary.ranking` reports `method` (`text` or `rrf`), `text.status/scored`, `visual.status/requested/scored/threshold` and, when fusion runs, `fusion.status/constant/accepted`. Sources carry `ranking.branch/rank/accepted_by` and scores such as `score_rerank_visual` and `score_fusion`. The supporting gates in `accepted_by` are `text`, `visual`, and `visual_recall`; each candidate occupies only one ranking branch. Neither rank scores nor `accepted` are factual-confidence probabilities.

`search`, `neighbors` and `facts` share these temporal modes:

- Current (default): retain historical, conflicting and future-dated claims from sources in scope. Explicit document governance rules determine which sources are in scope.
- `--as-of YYYY[-MM[-DD]]`: use the specified date or the last day of the given year or month. Structured facts and relations are filtered by start and applicable end dates. Records with `time_basis=unknown` are excluded from this graph view. Check dates in source passages separately. Document validity periods still apply.
- `--history`: include all states and label each record.

Statuses are `current`, `superseded`, `ended`, `not_started`, `time_unknown`, `doc_superseded` and `doc_archived`. Neighbourhood/fact responses report the scope and hidden-record count in `time`; `history` has no hidden count. The service applies correction rules; the skill does not access their files.

### Reading back the original

`context --ref` takes the chunk's `doc_id/content_version/chunk_revision` and index and reads from `chunk_index - before` to `chunk_index + after`, or the whole document with `--whole`. The service serves about 60 chunks per request; for a longer range the client sends consecutive requests and merges them into one result, its entries numbered through from S1, up to 300 chunks per command, and stops at the end of the document. `--whole` on a document of more than 300 chunks is an error and never returns its first 300 chunks as if they were all: starting from a fact or a neighbourhood relation, whose entry does not carry the document's length, the client learns it from the first chunks and reports the error then; when the length never shows and 300 chunks were read, the view says more may follow. The first line of the view gives the document's path, which chunks were read and how many the document has; each chunk carries only its place in the document. The returned chunks have the row shape of search hits, without stitching or budget truncation; picture chunks are marked the same way and `image --ref` works on them. Each batch is pinned to the first response’s document version and chunk revision. A version change, missing batch or nonconsecutive chunk sequence is an error: search again and obtain a fresh reference. Never combine batches from different document versions or chunk layouts.

### Original picture and crop

`image --ref` fetches the original of a picture chunk: the bitmap embedded in the PDF first, then a high-resolution render of its position on the page, and only then the picture in the parser cache; the output gives the saved path, type, size and source. A crop is a part of the same original and has no more pixels. For a chunk that is not a picture the service answers 404. The `--bbox` of `crop` is a 0–1 fraction or 0–1000 per-mille range over the original picture, not pixels: values above 1000 are rejected, and anything up to 1000 is read as per-mille, so pixel coordinates crop somewhere else without an error. Look at the original picture before choosing the region. A crop is a PNG. Image commands also return `display_markdown`, and `source_cite` / `source_file` when called through `--ref`. Inspect the saved file before embedding it beside the answer. Caption it with the original document and known figure/page, label crops as source-image crops, and list the original document among the references. The authenticated image API URL is not a public display URL.

### Graph neighbourhood

A name is matched against titles and aliases, ignoring case and spaces. Multiple matching identities return `ambiguous: true` and candidates without choosing a center. Select an ID using type, scope and sources; connection count does not resolve identity. Prefer `--ref` whenever an unambiguous label is available. When nothing matches, a few vector-similar candidates (with IDs) are offered; check them and look one up again with `--entity-id`. External identifiers also match names, and a merged entity ID can resolve to its current entity. If a graph rebuild invalidates a cached reference, relocate the entity by name in the original scope. A knowledge base without a current graph answers 404.

The response has the top-level keys `kb_id/kb_name/graph_version/found/entity/matches/candidates/direction/types/count/total/has_more/predicates/neighbors/time`. `entity` carries `id/title/type/upper/type_path/kind/external_ids/aliases/scope/degree/pagerank/description/docs/facts`. Each entry of `neighbors[]`:

- `type` (the predicate), `directed` and `direction`: only for a relation with `directed=true` does `out` mean the current entity is the subject and `in` that the far end is; `directed=false` is an undirected association that says nothing about subject, object or causality.
- `weight/npmi/cooccur`, `description` (a model summary, not original text), `type_violation` (the end types do not fit this kind of relation: a check at extraction, not proof that the relation is wrong), `relation_id`.
- `other`: the far-end entity's ID, title, type, upper class, kind, scope and its own relation count `degree`.
- `valid_from/valid_until`, `observed_first/observed_last`, `superseded_by/superseded_on`, `doc_status` and `status`: stated validity, observation dates and current/historical status.
- `evidence[]`: at most 3 chunks with `point_id/doc_id/chunk_index/content_version/rel_path/place/active`. The first one carries `excerpt` (at most 200 characters, the sentences of the evidence that name the far end) and `excerpt_match`: `both` when both ends are named in the chunk, `other` when only the far end is, `center` / `none` when the far end was not located (the compact view says so). When several relations share an excerpt the compact view prints it under the first and writes "same excerpt as N5" under the others. The excerpt is located by name in the original text, without a model; a text chunk that names the far end is preferred over a picture chunk, and an excerpt taken from a picture chunk has `visual=true` (that text is the vision model's description). Evidence with `active=false` has been deactivated and is not current grounds.

`predicates` is the number of relations of each kind (predicate) the entity has, independent of `limit` and `--type`; `total` is the number of relations under the same filter; these counts and `entity.facts` follow the selected temporal scope. There is no paging parameter: narrow with `--type` or raise `--limit`, since repeating the same request does not return a next page. `entity.docs` lists at most 12 document paths and is not a complete list. The graph also filters some relations, so a neighbourhood cannot prove that it holds "everything" in the documents.

### Listing entities and facts

Use these only when the question asks for a complete set. The `entities` response carries `total/offset/limit/count/has_more`, and the first page (`offset=0`) adds `types`: the number of entities per type in this knowledge base (the line at the top of the compact view, with the upper class in brackets). Each entity carries `id/title/type/upper/type_path/kind/external_ids/scope/degree/pagerank/aliases`, a `description` cut to 200 characters, `docs` (the 3 documents that mention it most) and `doc_count`, in descending `pagerank` order; entities that only appear on boilerplate pages and reference-number entities are not listed.

`facts`: `--match auto` tries an exact match first and containment when nothing matched. Ambiguous subject names return candidates and no selected subject; choose a subject ID before listing its facts. `facts[]` has the fields of the facts of `search` plus `evidence[]` (at most 3 chunks); `series_text` can contain records outside the displayed page, within the requested temporal scope. With a subject or document, the first page adds `properties`: the properties in that scope with counts, 50 at most. When "gaps in this retrieval" lists `spec_payload_missing`, the affected rows only have basic fields (the graph is switching versions); query again later.

The text of a fact row is a statement the pipeline composed from extracted fields, not the document's own words; read the evidence back with `context --ref` when the original is needed. Both endpoints list what the graph registered (the result of model extraction), not everything in the documents; a knowledge base without a current graph answers 404.

## Errors

On failure one line of JSON is written to stderr and the exit code is non-zero; an empty result is never returned silently. A mistyped label, a reference of the wrong kind, or a call whose stored response has been removed is reported as an error without sending a request.

## Relevant excerpts and follow-up evidence

When the source budget is tight, the service may select a contiguous query-relevant passage with `text_truncated=true`. `excerpt.char_start/char_end` records its character range in the original chunk (zero-based, end exclusive). The compact view retains the range and a `context --ref` cue; the passage is not rewritten. Older responses without offsets retain the existing readback cue.

References carry the originating time scope into context and exploration requests. Explicit time options take precedence. Use `facts --in-doc` for facts restricted to one document; a neighbourhood can include other documents, so check each source against the user's allowed scope.

Graph assertions retain `polarity`, `target_polarity`, `modality`, and `conditions`. Read these qualifiers together with the relation; `quality_state=needs_review` calls for checking its source; `type_violation` (shown as `type_unverified`) only says the end types do not fit this kind of relation, a check at extraction, not proof that the relation is wrong. `fact_kind` distinguishes observations, continuing states, and general reference facts. A newer observation does not invalidate an earlier one.

Text discovery appends graph-source originals to `sources` with `role=graph_followup` and their original S numbers. Use `show` to read cached text and `context` for adjacent passages. `retrieval_summary.graph.readback.examined` lists checked locators. `source_numbers` identifies the passages actually returned.

A scoped search using a versioned reference pins the content version. Query documents with different versions separately and combine their evidence.

Versioned document references pin keyword lookups and graph facts to their source version. Following an entity or relation requires its original graph version. On HTTP 409, repeat the original lookup before following the new reference. Original images and crops inherit the source query’s date or history scope.


### Focused evidence reading

`show CALL --sources` reads only the saved source passages, with stable S references, quality flags and complete pagination. `context --ref CALL:S1 --opening` reads chunk 0 of the same document version and inherits its time scope. It does not infer missing metadata. Use the normal context route for nearby text; `--opening` and `--whole` are mutually exclusive.
