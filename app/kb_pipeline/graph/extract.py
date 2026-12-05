"""Entity / relation extraction: prompt rendering, the gleaning loop, parsing, and storing results per unit.

The record syntax and the gleaning loop follow GraphRAG (see prompts.py); the parser fixes three upstream
defects: (1) `<|COMPLETE|>` is not preceded by `##` and gets glued onto the last field -- strip it before
splitting; (2) the gleaning rounds' output was appended straight after the first round -- each round is
parsed separately and then merged; (3) the Y/N verdict was neither stripped nor case-insensitive.
The first field is accepted with or without quotes, with half-width or full-width parentheses.

Each unit's result is stored in graph_extractions under (kb_id, unit_id, fingerprint): fingerprint
= model + type list + predicate list + language + gleaning rounds + prompt hash. An existing key is
skipped -- this table is at once the cache, the in-stage resume point and the basis of incremental builds.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from . import failures, prompts
from .quality import relation_qualifier, relation_semantics
from .time_context import extraction_context, apply_time_context, time_fields
from .tabletext import expand_wide_tables
from .llm import ChatClient, LLMSpec
from .units import UNIT_KINDS, Unit

RECORD_RE = re.compile(r"^[\(（\[]?\s*(.*?)\s*[\)）\]]?$", re.DOTALL)
_STRENGTH_RE = re.compile(r"-?\d+(?:\.\d+)?")
# Units below this many tokens get no gleaning: pressing "many were missed" on a hundred-odd tokens only
# forces the model to invent numeric values and pin numbers as entities (observed on kb_003).
GLEANING_MIN_TOKENS = 300
_WS_RE = re.compile(r"\s+")
_PREDICATE_CLEAN_RE = re.compile(r"[^a-z0-9_]+")


# Output caps per unit kind (LightRAG's quantity limits): boilerplate and listing pages spewing hundreds of
# related_to edges in one go were the main source of boilerplate entities on kb_003 / kb_002; spec tables
# (body units that contain tables) get a looser cap
RECORD_CAPS = {"body": (120, 50), "conclusion": (80, 40), "listing": (30, 20), "boilerplate": (8, 5)}
RECORD_CAPS_TABLE_BODY = (160, 80)
# Output budget of one extraction call. Measured 2026-09-12 on the 40 densest units of the product-documentation
# KB: median output 1285 tokens, maximum 3496, leaving only 15% headroom under 4096; by the record caps (table
# body: 160 entities + 80 relations) the output could in theory reach ten thousand. Tokens not generated cost
# nothing, so 8192; anything still truncated is requested again with twice the budget (see GraphExtractor._ask)
EXTRACT_MAX_TOKENS = 8192


@dataclass(frozen=True)
class ExtractionSchema:
    entity_types: tuple[str, ...]
    predicates: tuple[dict[str, Any], ...] = ()
    language: str = "English"
    parent_types: dict[str, str] = field(default_factory=dict)
    # type definitions (induced in the schema stage): the prompt's type menu "type: definition (parent: ...)"
    type_definitions: dict[str, str] = field(default_factory=dict)
    # few-shot examples generated from this KB's corpus (output of schema.generate_examples); empty means
    # prompts.DEFAULT_EXAMPLES
    examples: str = ""
    # subject types from the scenario profile (what a document is "about"); unused by extraction itself, used by
    # the view layer after the build
    subject_types: tuple[str, ...] = ()
    # 类型树({类型: 直接父类},父类是上层类或另一个类型)与逐类型作用域(global / document)
    type_parents: dict[str, str] = field(default_factory=dict)
    type_scopes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_model(cls, model: dict[str, Any], *, examples: str = "") -> "ExtractionSchema":
        """ontology 的模式字典 → 抽取用的 schema(模式阶段生成示例、测试用;建图走 build.extraction_schema_for)。"""
        from ..ontology import expand_model

        eff = expand_model(model or {})
        return cls(entity_types=tuple(eff["graph_entity_types"] or ()), predicates=tuple(eff["graph_predicates"] or ()),
                   language=str(eff["graph_language"] or "English"), parent_types=dict(eff["graph_parent_types"] or {}),
                   type_definitions=dict(eff["graph_type_definitions"] or {}), examples=examples,
                   subject_types=tuple((eff["graph_profile"] or {}).get("subject_types") or ()),
                   type_parents=dict(eff["graph_type_parents"] or {}), type_scopes=dict(eff["graph_type_scopes"] or {}))

    def type_path(self, type_name: str) -> list[str]:
        """[类型, 父类, …, 上层类](casefold):端点约束、按祖先查询都按这条链判。表外的类型只有它自己 + entity。"""
        from ..ontology import UPPER_CLASSES

        key = str(type_name or "").strip().casefold()
        paths = self._paths()
        if key in paths:
            return paths[key]
        upper = str((self.parent_types or {}).get(type_name) or "").casefold()
        tail = [upper] if upper in UPPER_CLASSES else ["entity"]
        return [key] + [t for t in tail if t != key]

    def _paths(self) -> dict[str, list[str]]:
        cached = self.__dict__.get("_paths_cache")
        if cached is None:
            from ..ontology import type_paths

            tree = dict(self.type_parents or {})
            for t, upper in (self.parent_types or {}).items():
                tree.setdefault(t, upper)
            cached = type_paths(tree)
            object.__setattr__(self, "_paths_cache", cached)
        return cached

    def endpoint_ok(self, type_name: str, ends: set[str]) -> bool:
        """端点约束:没有约束、"*"、或者类型链上任何一级(类型本身、父类、上层类)在允许的集合里。"""
        ends = {str(e).casefold() for e in ends}
        if not ends or "*" in ends:
            return True
        return any(t in ends for t in self.type_path(type_name))

    @property
    def predicate_names(self) -> tuple[str, ...]:
        return tuple(str(p.get("name") or "").strip() for p in self.predicates if str(p.get("name") or "").strip())

    def type_lookup(self) -> dict[str, str]:
        return {t.casefold(): t for t in self.entity_types}

    def predicate_lookup(self) -> dict[str, str]:
        return {normalize_predicate(n): n for n in self.predicate_names}

    def hard_predicates(self) -> set[str]:
        """Predicates whose endpoint constraint is hard: an edge outside it is left out of the graph."""
        return {normalize_predicate(str(p.get("name") or "")) for p in self.predicates if p.get("hard")}

    def allowed_ends(self) -> dict[str, tuple[set[str], set[str]]]:
        out: dict[str, tuple[set[str], set[str]]] = {}
        for p in self.predicates:
            name = normalize_predicate(str(p.get("name") or ""))
            if not name:
                continue
            src = {str(s).strip().casefold() for s in (p.get("source_parents") or []) if str(s).strip()}
            tgt = {str(s).strip().casefold() for s in (p.get("target_parents") or []) if str(s).strip()}
            out[name] = (src, tgt)
        return out


_LATEX_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathit|mathbf|textrm|operatorname)\s*\{([^{}]*)\}")
_LATEX_OVERLINE_RE = re.compile(r"\\overline\s*\{([^{}]*)\}")
_LATEX_SUBSUP_RE = re.compile(r"[_^]\s*\{([^{}]*)\}")
_LATEX_SUBSUP_BARE_RE = re.compile(r"[_^]([A-Za-z0-9])")
# recognisably LaTeX: a braced subscript / superscript, a known wrapper command, or a paired $...$ holding a
# subscript, superscript, command or brace
_LATEX_EVIDENCE_RE = re.compile(
    r"[_^]\s*\{|\\(?:text|mathrm|mathit|mathbf|textrm|operatorname|overline)\s*\{|\$[^$]*[_^\\{}][^$]*\$")


def _subsup(m: re.Match) -> str:
    """A subscript / superscript drops its marker and joins the preceding name (t_{AS} -> tAS); a numeric
    superscript after a digit keeps its ^ -- 10^{9} joined into 109 would be another number."""
    body = m.group(1)
    after_digit = m.start() > 0 and m.string[m.start() - 1].isdigit()
    if m.group(0)[0] == "^" and after_digit and re.match(r"[-+−]?\d", body):
        return "^" + body
    return body


def strip_latex(name: str) -> str:
    """Names parsed out of datasheets often carry LaTeX: $t_{\\text{AS}}$ -> tAS, $V_{CC}$ -> VCC,
    $\\overline{\\mathrm{CE}}$ -> CE# (overline = active low, written CE# in the body text). The same symbol is
    LaTeX in tables and plain text in the body; without normalisation they become two entities, and the LaTeX
    form has a very low vector similarity to questions.
    Only restored when the name is recognisably LaTeX: a lone $, backslash or underscore belongs to variable
    names, currencies and paths ($SKILL_DIR, A$, C:\\data\\my_file), and treating such names as LaTeX would turn
    them into different names."""
    text = str(name or "")
    if not _LATEX_EVIDENCE_RE.search(text):
        return text
    text = re.sub(r"\s+(?=\$?[_^]\{)", "", text)      # "t $_{AA}$": the space before a subscript
    text = text.replace("$", "")
    for _ in range(4):   # nesting: \overline{\mathrm{CE}}
        before = text
        text = _LATEX_WRAP_RE.sub(r"\1", text)
        text = _LATEX_OVERLINE_RE.sub(r"\1#", text)
        text = _LATEX_SUBSUP_RE.sub(_subsup, text)
        if text == before:
            break
    text = _LATEX_SUBSUP_BARE_RE.sub(_subsup, text)
    text = text.replace("\\", "").replace("{", "").replace("}", "")
    return text


_MATH_RE = re.compile(r"\$([^$]+)\$")
_LATEX_ESCAPED_RE = re.compile(r"\\([%#&])")


def _restore_math(m: re.Match) -> str:
    inner = m.group(1)
    plain = _LATEX_ESCAPED_RE.sub(r"\1", inner)
    for _ in range(4):
        before = plain
        plain = _LATEX_OVERLINE_RE.sub(r"\1", _LATEX_WRAP_RE.sub(r"\1", plain))
        if plain == before:
            break
    if "\\" in plain or (plain == inner and not _LATEX_SUBSUP_RE.search(inner)):
        return m.group(0)
    return strip_latex(m.group(0))


def strip_math(text: str) -> str:
    """LaTeX in value text (a fact's value, unit and conditions): only paired $...$ fragments are restored, and
    only when the fragment holds a braced subscript / superscript, a known wrapper command or an escaped symbol
    and no other command ($V_{CC}$ + 0.5 -> VCC + 0.5, $5\\%$ -> 5%). Everything else is left exactly as it is:
    a lone $, backslash or brace belongs to currencies, paths and variable names ($85K, ${HOME}_dir,
    team\\members), all of which strip_latex would delete; commands such as \\frac{1}{2} or \\pm leave only a run
    of letters and digits once the backslash is gone, so they are better kept verbatim."""
    return _MATH_RE.sub(_restore_math, str(text or ""))


def normalize_name(name: str) -> str:
    """Display name: strip quotes and surrounding whitespace, collapse whitespace, restore LaTeX symbols. Case is
    left alone -- the case of device part numbers is meaningful; merging relies on entity_key's case-insensitive
    comparison."""
    text = unicodedata.normalize("NFKC", strip_latex(str(name or "")))
    text = text.strip().strip("\"'`“”‘’").strip()
    return _WS_RE.sub(" ", text)


def entity_key(name: str) -> str:
    return normalize_name(name).casefold()


# ── Entity-name validity gate: code fragments, equations and whole questions
# are not entity names. The gate checks form rather than topic. ──
_NAME_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_NAME_WORD_RE = re.compile(r"[\w\u4e00-\u9fff]")
# A code statement needs the shape of one (F7): "Create ML", "Update Manager", "Select Committee" or "Delete key" are
# names; the first word alone used to reject them
_CODE_STMT_RE = re.compile(
    r"^(?:select\b.+\bfrom\b|insert\s+into\b|update\s+\S+\s+set\b|delete\s+from\b"
    r"|(?:create|alter|drop)\s+(?:or\s+replace\s+)?(?:temporary\s+|temp\s+)?"
    r"(?:table|index|view|database|schema|function|procedure|trigger|sequence)\b"
    r"|with\s+(?:recursive\s+)?\w+\s+as\s*\()", re.IGNORECASE | re.DOTALL)
# F7: a document's name is its title, which can be long and can be a question ("What Makes a Good Agent? A Survey")
DOCUMENT_NAME_MAX = 200
_LATEX_WORD_RE = re.compile(r"\b(langle|rangle|frac|sqrt|hat|dagger|sum|int|partial|prime|nabla|varepsilon)\b")
_SHORT_CALL_RE = re.compile(r"^[A-Za-z]{1,8}\([a-z0-9,\s]{1,3}\)$")


def entity_name_ok(name: str, *, document: bool = False) -> bool:
    """Whether a name can be an entity: domain-independent, looks at form only. Rejects equations / formula
    fragments, code statements, half sentences ending in punctuation, questions, pure symbols and over-long
    strings; single Chinese characters (liver, spleen) and single letters (variable names) pass -- single-letter /
    symbol names are handled by entity resolution per document scope and are not merged across documents.
    document: the name of a document-type entity (upper class document) is its title, which may run past 60
    characters and may be a question (F7); the other checks hold."""
    text = normalize_name(name)
    if not text or len(text) > (DOCUMENT_NAME_MAX if document else 60):
        return False
    if not _NAME_WORD_RE.search(text):
        return False                                   # pure symbols / punctuation
    if "=" in text or ";" in text:
        return False                                   # equations, assignments, statements
    if text[-1] in ",，、:：!！" or text.endswith("...") or text.endswith("…"):
        return False                                   # half sentence / truncated
    if not document and ("?" in text or "？" in text):
        return False                                   # a question
    if _CODE_STMT_RE.match(text):
        return False
    if text.startswith("(") and text.endswith(")"):
        return False                                   # formula fragments like (hat a dagger)
    if len(_LATEX_WORD_RE.findall(text)) >= 2 or _SHORT_CALL_RE.match(text):
        return False                                   # LaTeX-restored symbol strings, function notation like fr(q)
    return True


# ── Grounding filter: example names from the prompt leaking into the extraction results (2026-09-12: an example
#    product name showed up in documents that never mention it) ──
_EXAMPLE_LEAD_RE = re.compile(r"(?:such as|like|e\.g\.|for example|for instance|例如|比如|譬如)\s*([^;.;。]+)", re.IGNORECASE)
_EXAMPLE_ENTITY_RE = re.compile(r'\(\s*["“]?entity["”]?\s*<\|>\s*([^<]+?)\s*<\|>')


def _ground_norm(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text or ""))).casefold()


def prompt_example_names(schema: "ExtractionSchema") -> set[str]:
    """Names that appear as examples in the prompt: those listed after such as / e.g. in the type definitions, and
    the entity records in the corpus examples."""
    names: set[str] = set()
    for definition in (schema.type_definitions or {}).values():
        for m in _EXAMPLE_LEAD_RE.finditer(str(definition or "")):
            for n in re.split(r",|、|/| or |;", m.group(1)):
                n = n.strip(" '\"()（）")
                if 1 < len(n) <= 40:
                    names.add(_ground_norm(n))
    for m in _EXAMPLE_ENTITY_RE.finditer(str(schema.examples or "")):
        n = _ground_norm(normalize_name(m.group(1)))
        if n:
            names.add(n)
    return names


def ground_records(entities: list[dict[str, Any]], relations: list[dict[str, Any]], *, context: str,
                   example_names: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Drop entities whose name is a prompt example yet cannot be found in the unit text + document name + section,
    together with their relations. Names that really occur in the text are never touched; the comparison
    normalises full / half width, whitespace and case. Returns (entities, relations, number of dropped entities)."""
    if not example_names or not entities:
        return entities, relations, 0
    ctx = _ground_norm(context)
    dropped: set[str] = set()
    kept: list[dict[str, Any]] = []
    for ent in entities:
        n = _ground_norm(ent.get("name"))
        if n and n in example_names and n not in ctx:
            dropped.add(entity_key(str(ent.get("name") or "")))
            continue
        kept.append(ent)
    if not dropped:
        return entities, relations, 0
    rels = [r for r in relations if entity_key(str(r.get("source") or "")) not in dropped and entity_key(str(r.get("target") or "")) not in dropped]
    return kept, rels, len(dropped)


def normalize_predicate(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    text = _PREDICATE_CLEAN_RE.sub("", text).strip("_")
    return text


def predicate_menu(schema: ExtractionSchema) -> str:
    """The predicate menu in the prompt. It used to list names only, and the descriptions and endpoint constraints
    (source_parents -> target_parents) were used only afterwards to flag type violations -- the model had never
    seen the constraints, so the violation rate was naturally high (Codex review F05). Now each name carries its
    description and "who -> whom"; the related_to fallback still comes last."""
    items: list[str] = []
    for p in schema.predicates:
        name = str(p.get("name") or "").strip()
        if not name:
            continue
        detail = str(p.get("description") or "").strip()
        src = [str(x).strip() for x in (p.get("source_parents") or ()) if str(x).strip()]
        tgt = [str(x).strip() for x in (p.get("target_parents") or ()) if str(x).strip()]
        if src or tgt:
            detail = (detail + " " if detail else "") + f"({'|'.join(src) or 'any'} -> {'|'.join(tgt) or 'any'})"
        items.append(f"{name}: {detail}" if detail else name)
    if prompts.DEFAULT_PREDICATE not in schema.predicate_names:
        items.append(prompts.DEFAULT_PREDICATE)
    return "; ".join(items)


def type_menu(schema: ExtractionSchema) -> str:
    """The type menu in the prompt: "type: definition (parent: parent type)". Types without a definition get only
    the name and parent. Definitions are induced in the schema stage (prompts.TYPE_DEFINITIONS_PROMPT): for
    neighbouring types such as pin vs signal or parameter vs characteristic, names alone gave a high violation
    rate (34.6% on kb_001); the model has to see "what it is and what it is not" to choose accurately."""
    items: list[str] = []
    for t in schema.entity_types:
        definition = str((schema.type_definitions or {}).get(t) or "").strip().rstrip(".")
        parent = str((schema.type_parents or {}).get(t) or (schema.parent_types or {}).get(t) or "").strip()
        if parent == t:
            parent = ""                      # 上层类直接当类型用:没有更上一层
        head = f"{t}: {definition}" if definition else t
        items.append(f"{head} (parent: {parent})" if parent else head)
    return "; ".join(items)


def record_caps(unit_kind: str | None, *, has_table: bool = False) -> tuple[int, int]:
    """(total record cap, entity record cap): by unit kind; body units that contain tables get a looser cap."""
    kind = str(unit_kind or "body")
    if kind == "body" and has_table:
        return RECORD_CAPS_TABLE_BODY
    return RECORD_CAPS.get(kind, RECORD_CAPS["body"])


def render_extract_prompt(unit_text: str, *, section: str, schema: ExtractionSchema, document: str = "",
                          unit_kind: str | None = None, has_table: bool = False, document_date: str = "",
                          table_recovery: bool = False) -> str:
    total, entities = record_caps(unit_kind, has_table=has_table)
    template = prompts.TABLE_GRAPH_EXTRACTION_PROMPT if table_recovery else prompts.GRAPH_EXTRACTION_PROMPT
    return template.format(
        entity_types=type_menu(schema),
        predicates=predicate_menu(schema),
        language=schema.language or "English",
        examples=(schema.examples or "").strip() or prompts.DEFAULT_EXAMPLES,
        document=document or "(unknown)",
        # 文档日期(方案第 6 条):「下周」「月底」、缺年份的日期按它换算,事件名字带上日期
        document_date=document_date or "(unknown)",
        section=section or "(no section)",
        max_records=int(total), max_entities=int(entities),
        input_text=unit_text,
    )


def _split_records(text: str) -> list[str]:
    body = str(text or "").replace(prompts.COMPLETION_DELIMITER, "")
    records: list[str] = []
    for raw in body.split(prompts.RECORD_DELIMITER):
        raw = raw.strip()
        if not raw:
            continue
        m = RECORD_RE.match(raw)
        records.append(m.group(1) if m else raw)
    return records


ENTITY_KINDS = ("instance", "class")
# 关系的起止:start..end,两边各是 YYYY / YYYY-MM / YYYY-MM-DD,可以缺一边;只写一个日期当起点
_PERIOD_SPLIT_RE = re.compile(r"\s*(?:\.\.|…|～|~|至|到|—|–|\bto\b)\s*", re.IGNORECASE)


def parse_period(value: str) -> tuple[str, str] | None:
    """关系记录的最后一段 → (valid_from, valid_until);看不出是时间段返回 None(那一段是描述的一部分)。空串是「没写时间」。"""
    from .temporal import parse_date

    text = str(value or "").strip().strip("\"'“”‘’")
    if text in ("", "-", "—", "none", "None", "null", "N/A", "n/a"):
        return ("", "")
    parts = _PERIOD_SPLIT_RE.split(text, maxsplit=1)
    if len(parts) == 2:
        a, b = parts
        start = parse_date(a) if a.strip() else ""
        end = parse_date(b) if b.strip() else ""
        if (a.strip() and not start) or (b.strip() and not end) or not (start or end):
            return None
        if start and end and start > end:
            start, end = end, start
        return (start or "", end or "")
    only = parse_date(text)
    if only and len(text) <= 12:
        return (only, "")
    return None


# 提示词要的关系强度是 1 到 10 的分数(prompts.GRAPH_EXTRACTION_PROMPT 的 relationship_strength)
STRENGTH_MIN, STRENGTH_MAX = 1.0, 10.0


def _strength(value: str) -> float:
    """强度一段 → 落在合法区间里的数;没有数按最低的 1。读错了段(年份、编号)也不会带着几千的强度进图:下游按全图
    最大的 strength_sum 归一,一条 2021 会把其余关系的强度分量都压成零。"""
    m = _STRENGTH_RE.search(str(value or ""))
    if not m:
        return STRENGTH_MIN
    try:
        return max(STRENGTH_MIN, min(STRENGTH_MAX, float(m.group(0))))
    except ValueError:
        return STRENGTH_MIN


_EXTRACTION_NUDGE = ("Your previous reply was not in the required record format. Reply again using ONLY the record format "
                     "described in the instructions (\"entity\" / \"relationship\" tuples with the given delimiters), "
                     "and finish with " + prompts.COMPLETION_DELIMITER + ". If there is genuinely nothing to extract, "
                     "reply with " + prompts.COMPLETION_DELIMITER + " only.")


def extraction_response_ok(text: str, schema: "ExtractionSchema | None" = None) -> bool:
    """For ChatClient.chat(validate=...) (final review F09): a response must either contain at least one well-formed
    record (entity / relation / unit classification) or state "nothing to extract" with the completion delimiter
    alone. Plain prose or nothing but malformed records fails -- such responses used to be parsed as zero
    entities, cached as successes, and hit forever after. With the unit's schema the check knows document types,
    whose titles pass the name gate (F7), and a relation to a title typed in another reply of the unit counts."""
    body = str(text or "")
    ents, rels, stats = parse_records(body, schema, invert=False)
    if ents or rels or stats.get("unit_kind"):
        return True
    return prompts.COMPLETION_DELIMITER in body and stats["records"] == 0


# a strength as the model writes it: 8, 0.8, 8/10, 8 (strong), high
_STRENGTH_LIKE_RE = re.compile(r"^\s*(?:-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?(?:\s*\(.*\))?|high|medium|low|strong|weak)\s*$", re.I)


def parse_records(text: str, schema: ExtractionSchema | None = None, *,
                  invert: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Parse one model output into (entities, relations, stats). No merging across records.
    invert=False: inverse predicates (follows, caused_by ...) are not decided here but marked "_inverse", for a
    caller that decides them once a unit's every reply is read (GraphExtractor: a gleaning reply often relates
    entities typed in the first reply). The same goes for a relation whose end passes the name check only as a
    document title (F7): it stands only when that end is a document-type entity of the unit, which can be typed
    after the relation or in another reply; it is marked "_document_ends" and decided by resolve_document_ends."""
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    inversions: list[tuple[dict[str, Any], str]] = []
    stats = {"records": 0, "malformed": 0, "unknown_types": 0, "unknown_predicates": 0}
    types = schema.type_lookup() if schema else {}
    predicates = schema.predicate_lookup() if schema else {}
    for record in _split_records(text):
        fields = [f.strip() for f in record.split(prompts.TUPLE_DELIMITER)]
        stats["records"] += 1
        if len(fields) < 2:
            stats["malformed"] += 1
            continue
        kind = fields[0].strip().strip("\"'“”‘’").lower()
        if kind == "unit":
            value = fields[1].strip().strip("\"'“”‘’").lower()
            stats["unit_kind"] = value if value in UNIT_KINDS else "body"   # type: ignore[assignment]
            # whether the reply named a valid kind: an unreadable value is read as body, which must not overturn a
            # structural call (R2)
            stats["unit_kind_explicit"] = int(value in UNIT_KINDS)
            continue
        if kind == "entity":
            if len(fields) < 4:
                stats["malformed"] += 1
                continue
            name = normalize_name(fields[1])
            raw_type = normalize_name(fields[2])
            if not name:
                stats["malformed"] += 1
                continue
            canonical = types.get(raw_type.casefold()) if types else raw_type
            known = canonical is not None
            canonical = canonical if known else raw_type.lower()
            if not entity_name_ok(name, document=bool(schema) and known and _is_document_type(schema, canonical)):
                stats["bad_names"] = int(stats.get("bad_names", 0)) + 1
                continue
            if not known:
                stats["unknown_types"] += 1
            rest = fields[3:]
            kind_value = ""
            if len(rest) >= 2 and rest[-1].strip().strip("\"'“”‘’").lower() in ENTITY_KINDS:
                kind_value = rest[-1].strip().strip("\"'“”‘’").lower()
                rest = rest[:-1]
            entities.append({
                "name": name, "type": canonical, "type_raw": raw_type,
                "description": " ".join(rest).strip(), "kind": kind_value or "instance",
            })
        elif kind == "relationship":
            if len(fields) < 5:
                stats["malformed"] += 1
                continue
            source = normalize_name(fields[1])
            target = normalize_name(fields[2])
            metadata: dict[str, Any] = {}
            carries_metadata = fields[-1].lstrip().startswith("{")
            if carries_metadata:
                try:
                    metadata = json.loads(fields[-1])
                    if not isinstance(metadata, dict):
                        raise ValueError("relationship metadata must be an object")
                except (ValueError, TypeError):
                    metadata = {"polarity": "uncertain"}
                    stats["malformed_metadata"] = stats.get("malformed_metadata", 0) + 1
                fields = fields[:-1]
            period = None
            new_format = False
            if len(fields) >= 7 and _STRENGTH_RE.fullmatch(fields[-2].strip() or "x"):
                period = parse_period(fields[-1])
                # 起止一段解析不出来(2021..present;把 <|> 写成 |>、和后面的元数据粘成了一段)仍然是新格式,强度还在
                # 倒数第二段。只有最后一段本身是个数的才可能是旧格式:描述里带分隔符、强度在最后
                new_format = period is not None or not _STRENGTH_RE.fullmatch(fields[-1].strip() or "x")
            if new_format:
                # 新格式:… 描述 <|> 强度 <|> 起止
                predicate_raw, description, strength = fields[3], " ".join(fields[4:-2]).strip(), fields[-2]
            elif len(fields) >= 6:
                predicate_raw, description, strength = fields[3], " ".join(fields[4:-1]).strip(), fields[-1]
            else:
                predicate_raw, description, strength = "", fields[3], fields[4]
            valid_from, valid_until = period or ("", "")
            if not source or not target:
                stats["malformed"] += 1
                continue
            # B9: judged by the record's structure. A record whose target is missing has slid one field: the predicate
            # stands in the target's place, the description in the predicate's and the strength in the description's.
            # All three together count: a known predicate in the target slot, no predicate in the predicate slot, and
            # a strength right after it. A target that merely shares a predicate's name has its predicate and then its
            # description after it, even when that predicate is a phrase the schema lacks (is the maker of); the old
            # format without a predicate slot (five fields, no metadata) has its description there by design. Names
            # holding <| or |> are names (<|endoftext|>, R's |> pipe). Strength and period are read leniently as before
            # (8/10, high, a period without a strength). An uncaught slid record is dropped at merge (its target is
            # no entity), so what this decides is the count and whether a reply of nothing else is asked again
            third = normalize_predicate(fields[3])
            slid = (bool(predicates) and (carries_metadata or len(fields) >= 6) and len(fields) >= 5
                    and normalize_predicate(fields[2]) in predicates and third not in predicates
                    and third != prompts.DEFAULT_PREDICATE and bool(_STRENGTH_LIKE_RE.match(fields[4])))
            if slid:
                stats["malformed"] += 1
                continue
            document_ends = [n for n in (source, target) if not entity_name_ok(n)]
            if any(not entity_name_ok(n, document=True) for n in document_ends):
                stats["bad_names"] = int(stats.get("bad_names", 0)) + 1
                continue
            predicate = normalize_predicate(predicate_raw)
            if predicate and predicate != prompts.DEFAULT_PREDICATE:
                if predicates:
                    if predicate not in predicates:
                        stats["unknown_predicates"] += 1
                        predicate = prompts.DEFAULT_PREDICATE
                    else:
                        predicate = normalize_predicate(predicates[predicate])
            else:
                predicate = prompts.DEFAULT_PREDICATE
            from ..ontology import INVERSE_PREDICATES

            inverse = INVERSE_PREDICATES.get(normalize_predicate(predicate_raw))
            row = {
                "source": source, "target": target, "predicate": predicate,
                "predicate_raw": normalize_predicate(predicate_raw),
                "description": description, "strength": _strength(strength),
                **relation_semantics(metadata),
                **{k: metadata[k] for k in ("observed_at", "period_text", "time_source_id", "time_source_quote") if metadata.get(k)},
                "valid_from": valid_from, "valid_until": valid_until,
            }
            if inverse and (not predicates or inverse in predicates):
                inversions.append((row, inverse))         # decided once the reply's entity records are all read
            if document_ends:
                row["_document_ends"] = document_ends     # only a document's title may be named like this (F7)
            relations.append(row)
        else:
            stats["malformed"] += 1
    if invert:
        relations = resolve_document_ends(relations, entities, schema, stats)
    if inversions and invert:
        _invert_supported(inversions, entities, schema, stats)
    elif inversions:
        for row, inverse in inversions:
            row["_inverse"] = inverse
    return entities, relations, stats


def _is_document_type(schema: "ExtractionSchema", type_name: str) -> bool:
    return "document" in schema.type_path(type_name)


def resolve_document_ends(relations: list[dict[str, Any]], entities: list[dict[str, Any]], schema: "ExtractionSchema | None",
                          stats: dict[str, Any]) -> list[dict[str, Any]]:
    """Decide the relations marked "_document_ends" (F7): an end named like a title (long, a question) stands only when
    an entity of the unit with that name is of a document type; otherwise the relation goes, counted in bad_names."""
    documents = {entity_key(e["name"]) for e in entities if schema is not None and _is_document_type(schema, e["type"])}
    kept = []
    for row in relations:
        ends = row.pop("_document_ends", None)
        if ends and not all(entity_key(n) in documents for n in ends):
            stats["bad_names"] = int(stats.get("bad_names", 0)) + 1
            continue
        kept.append(row)
    return kept


def _invert_supported(inversions: list[tuple[dict[str, Any], str]], entities: list[dict[str, Any]],
                      schema: ExtractionSchema | None, stats: dict[str, Any]) -> None:
    """follows(A, B) = precedes(B, A), caused_by(A, B) = causes(B, A) ...: event relations keep one direction. The
    inversion used to be done on the name alone, and "the lab follows the standard" became "the standard precedes the
    lab" (C9). It is done now only when the endpoints' types show the inverted relation is the inverse predicate's:
    each must be typed in the unit with a type the predicate takes -- the schema's declaration, or, where that is
    missing or open to any type ("*"), the core event predicate's (precedes: event to event). A year in a name or an
    open declaration is no evidence of order: versioned documents carry years too. Otherwise the relation keeps its
    original predicate, direction and source."""
    from ..ontology import EVENT_PREDICATES

    declared = schema.allowed_ends() if schema else {}
    core = {normalize_predicate(p["name"]): ({str(s).casefold() for s in p["source_parents"]},
                                             {str(t).casefold() for t in p["target_parents"]}) for p in EVENT_PREDICATES}
    typed: dict[str, str] = {}
    for e in entities:                    # the first type wins: consolidate keeps it for the stored entity
        typed.setdefault(entity_key(e["name"]), str(e.get("type") or ""))

    def fits(name: str, allowed: set[str]) -> bool:
        if "*" in allowed:                # only the core definition opens a side to any type (results_in's result)
            return True
        kind = typed.get(entity_key(name))
        if not kind or not allowed:
            return False
        return schema.endpoint_ok(kind, allowed) if schema else kind.casefold() in allowed

    for row, inverse in inversions:
        core_src, core_tgt = core.get(inverse, (set(), set()))
        src, tgt = declared.get(inverse) or (set(), set())
        src = core_src if not src or "*" in src else src
        tgt = core_tgt if not tgt or "*" in tgt else tgt
        if fits(row["target"], src) and fits(row["source"], tgt):
            row.update(source=row["target"], target=row["source"], predicate=inverse)
        else:
            stats["inversions_kept"] = int(stats.get("inversions_kept", 0)) + 1


def consolidate(entities: list[dict[str, Any]], relations: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplication within one unit: entities are merged by key (descriptions deduplicated, first type kept,
    mentions counted), relations by (source, target, predicate) (maximum strength, descriptions deduplicated)."""
    by_key: dict[str, dict[str, Any]] = {}
    for e in entities:
        key = entity_key(e["name"])
        slot = by_key.get(key)
        if slot is None:
            slot = by_key[key] = {
                "name": e["name"], "key": key, "type": e["type"], "descriptions": [], "mentions": 0,
                "types": {}, "kinds": {},
            }
        slot["mentions"] += 1
        slot["types"][e["type"]] = slot["types"].get(e["type"], 0) + 1
        kind = str(e.get("kind") or "instance")
        slot["kinds"][kind] = slot["kinds"].get(kind, 0) + 1
        slot["kind"] = "class" if slot["kinds"].get("class", 0) > slot["kinds"].get("instance", 0) else "instance"
        desc = str(e.get("description") or "").strip()
        if desc:
            _absorb_description(slot["descriptions"], desc)
    rels: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in relations:
        sk, tk = entity_key(r["source"]), entity_key(r["target"])
        if not sk or not tk or sk == tk:
            continue
        rkey = (sk, tk, r["predicate"], relation_qualifier(r))
        slot = rels.get(rkey)
        if slot is None:
            slot = rels[rkey] = {
                "source": r["source"], "target": r["target"], "source_key": sk, "target_key": tk,
                "predicate": r["predicate"], "predicate_raw": r.get("predicate_raw", ""),
                "descriptions": [], "strength": float(r.get("strength") or 1.0),
                **relation_semantics(r),
                **time_fields(r),
                "valid_from": "", "valid_until": "",
            }
        slot["strength"] = max(slot["strength"], float(r.get("strength") or 1.0))
        # 同一单元里重复的关系:起止取写明了的那条(补漏轮常补上首轮没写的时间)
        if not slot["valid_from"] and r.get("valid_from"):
            slot["valid_from"] = str(r["valid_from"])
        if not slot["valid_until"] and r.get("valid_until"):
            slot["valid_until"] = str(r["valid_until"])
        desc = str(r.get("description") or "").strip()
        if desc:
            _absorb_description(slot["descriptions"], desc)
    return list(by_key.values()), list(rels.values())


def _absorb_description(descriptions: list[str], desc: str) -> None:
    """Descriptions of the same entity within one unit: gleaning rounds often rewrite the first round's description
    at greater length (LightRAG's "longer wins"). A new description that contains an old one replaces it, one
    contained in an old one is dropped, otherwise both are kept; exact duplicates are not repeated."""
    folded = desc.casefold()
    for i, old in enumerate(descriptions):
        old_f = old.casefold()
        if folded == old_f or folded in old_f:
            return
        if old_f in folded:
            descriptions[i] = desc
            return
    descriptions.append(desc)


def prompt_hash() -> str:
    from .time_context import BASE_INSTRUCTIONS, INSTRUCTIONS, NO_RECORDS_LINE, VERSION
    parts = [prompts.GRAPH_EXTRACTION_PROMPT, prompts.TABLE_GRAPH_EXTRACTION_PROMPT,
             prompts.DEFAULT_EXAMPLES, prompts.CONTINUE_PROMPT, prompts.CONTINUE_BUDGET_NOTE, prompts.LOOP_PROMPT,
             INSTRUCTIONS, BASE_INSTRUCTIONS, NO_RECORDS_LINE, VERSION]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def extraction_fingerprint(spec: LLMSpec, schema: ExtractionSchema, *, max_gleanings: int) -> str:
    # 类型菜单(含定义与父类)、本库 few-shot、按单元类型的上限都进指纹 —— 它们都在提示词里,
    # 改了缓存就失效;谓词清单仍按提示词里的完整形态(名字 + 描述 + 端点)算。
    # 版本标签跟着落库的产出走:extract-v6 起名字只在看得出是 LaTeX 时才还原;extract-v7 起实体带类与实例、关系带起止;
    # extract-v8 (B4): a unit called boilerplate only by a profile heading word is extracted with the body budget;
    # (B3) a unit without source time context gets the short base and a line that no records apply (after "Output:")
    caps = ",".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(RECORD_CAPS.items())) + f",table={RECORD_CAPS_TABLE_BODY[0]}/{RECORD_CAPS_TABLE_BODY[1]}"
    raw = "|".join([
        "extract-v8", spec.model_id, spec.protocol,
        type_menu(schema), predicate_menu(schema), schema.language or "",
        hashlib.sha256((schema.examples or "").encode("utf-8")).hexdigest()[:16], caps,
        str(int(max_gleanings)), str(GLEANING_MIN_TOKENS), prompt_hash(),
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@dataclass
class ExtractionResult:
    unit_id: str
    entities: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    calls: int
    stats: dict[str, Any]

    @property
    def unit_kind(self) -> str:
        """The model's verdict on this unit (body / listing / boilerplate); body when not given."""
        value = str(self.stats.get("unit_kind") or "body")
        return value if value in UNIT_KINDS else "body"


class GraphExtractor:
    """One call (plus gleaning) per unit, producing the unit's entities and relations."""

    def __init__(self, client: ChatClient, schema: ExtractionSchema, *, max_gleanings: int = 1,
                 max_tokens: int = EXTRACT_MAX_TOKENS) -> None:
        self.client = client
        self.schema = schema
        self.max_gleanings = max(0, int(max_gleanings))
        self.max_tokens = int(max_tokens)
        self.example_names = prompt_example_names(schema)

    @property
    def fingerprint(self) -> str:
        return extraction_fingerprint(self.client.spec, self.schema, max_gleanings=self.max_gleanings)

    def extract(self, unit: Unit) -> ExtractionResult:
        has_table = any(str(b).lower() == "table" for b in (unit.block_types or []))
        # B4: a boilerplate call resting only on a profile heading word (weak, see units.classify_unit) is extracted
        # with the body budget: the model may call it body afterwards (merge.combine_unit_kind), and what the capped
        # first call did not produce could not be recovered then
        budget_kind = "body" if getattr(unit, "kind_weak", False) else unit.kind
        # wide tables are shown to the model as "column: value" pairs (tabletext): the model miscounts columns in rows of a dozen cells
        prompt = render_extract_prompt(expand_wide_tables(unit.text) or unit.text, section=unit.section_label, schema=self.schema,
                                       document=unit.document_label, unit_kind=budget_kind, has_table=has_table,
                                       document_date=str(getattr(unit, "doc_date", "") or ""))
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt + "\n" + extraction_context(unit)}]
        entities: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []
        stats: dict[str, Any] = {"records": 0, "malformed": 0, "unknown_types": 0, "unknown_predicates": 0, "gleanings": 0,
                                 "truncated": 0}
        calls = 0
        failures.step("first_call")
        response, n = self._ask(messages, stats)
        calls += n
        self._absorb(response, entities, relations, stats)
        failures.holds(entities=len(entities), relations=len(relations))
        from .tabletext import contains_table
        if (self.max_gleanings and unit.n_tokens < GLEANING_MIN_TOKENS and not entities and not relations
                and stats.get("unit_kind") != "boilerplate" and (has_table or contains_table(unit.text))):
            # A terse table may be mistaken for unexplained codes. Retry only an
            # empty result, within the configured gleaning allowance. Existing
            # nonempty extractions and ordinary prose keep their original path.
            recovery = render_extract_prompt(expand_wide_tables(unit.text) or unit.text,
                section=unit.section_label, schema=self.schema, document=unit.document_label,
                unit_kind=budget_kind, has_table=has_table,
                document_date=str(getattr(unit, "doc_date", "") or ""), table_recovery=True)
            failures.step("table_recovery")
            response, n = self._ask([{"role": "user", "content": recovery + "\n" + extraction_context(unit)}], stats)
            calls += n
            stats["table_recovery"] = 1
            stats["gleanings"] += 1
            previous_kind = stats.pop("unit_kind", "body")
            previous_explicit = stats.pop("unit_kind_explicit", 0)
            self._absorb(response, entities, relations, stats)
            failures.holds(entities=len(entities), relations=len(relations))
            if not entities and not relations:
                stats["unit_kind"] = previous_kind
                stats["unit_kind_explicit"] = previous_explicit
        rounds = self.max_gleanings if unit.n_tokens >= GLEANING_MIN_TOKENS else 0
        glean = prompts.CONTINUE_PROMPT
        if budget_kind == "boilerplate":
            # B4: hard-evidence boilerplate keeps its limit through gleaning; records over it are not cut afterwards
            # (a supported entity can come late, and cutting it would leave its edges without an end)
            total, ents = record_caps("boilerplate")
            glean = prompts.CONTINUE_PROMPT + prompts.CONTINUE_BUDGET_NOTE.format(max_records=total, max_entities=ents)
        for round_index in range(rounds):
            messages = messages + [{"role": "assistant", "content": response},
                                   {"role": "user", "content": glean}]
            failures.step("gleaning")
            response, n = self._ask(messages, stats)
            calls += n
            stats["gleanings"] += 1
            self._absorb(response, entities, relations, stats)
            failures.holds(entities=len(entities), relations=len(relations))
            if round_index >= rounds - 1:
                break
            messages = messages + [{"role": "assistant", "content": response},
                                   {"role": "user", "content": prompts.LOOP_PROMPT}]
            # the answer to the yes/no question becomes response: it is what the next round appends to the history.
            # Appending the previous gleaning output instead would put that output into the history twice, as if
            # the model had answered the yes/no question with it
            failures.step("continue_question")
            response = self.client.chat(messages, max_tokens=8)
            failures.returned()
            calls += 1
            if not response.strip().upper().startswith("Y"):
                break
        failures.step("postprocess")
        # a relation named by a document title stands when the unit typed that title as a document, in any reply (F7)
        relations = resolve_document_ends(relations, entities, self.schema, stats)
        # inverse predicates are decided with every entity the unit's replies typed (C9)
        pending = [(r, r.pop("_inverse")) for r in relations if r.get("_inverse")]
        if pending:
            _invert_supported(pending, entities, self.schema, stats)
        context = "\n".join([unit.text or "", unit.document_label or "", unit.section_label or "", unit.rel_path or ""])
        entities, relations, ungrounded = ground_records(entities, relations, context=context, example_names=self.example_names)
        stats["ungrounded"] = ungrounded
        for row in relations:
            apply_time_context(row, dict(row), unit)
            row.pop("time_source_id", None)
            row.pop("time_source_quote", None)
        entities, relations = consolidate(entities, relations)
        return ExtractionResult(unit_id=unit.unit_id, entities=entities, relations=relations, calls=calls, stats=stats)

    def _response_ok(self, text: str) -> bool:
        return extraction_response_ok(text, self.schema)

    def _ask(self, messages: list[dict[str, str]], stats: dict[str, Any]) -> tuple[str, int]:
        """One extraction call. When the output is truncated by max_tokens, the records already written are usable
        but the rest is lost, and this step used to ignore finish_reason, so the loss left no trace: now the call
        is repeated with twice the budget; if still truncated, the longer reply is kept and truncated is counted.
        Returns (text, number of calls)."""
        meta: dict[str, Any] = {}
        response = self.client.chat(messages, max_tokens=self.max_tokens, validate=self._response_ok,
                                    correction=_EXTRACTION_NUDGE, meta=meta)
        failures.returned()
        calls = 1
        if meta.get("truncated"):
            if failures.active():
                # the truncated reply is not merged yet: if the doubled retry fails, its records go with the unit
                ents, rels, _ = parse_records(response, self.schema)
                failures.pending(entities=len(ents), relations=len(rels))
            failures.step("retry_doubled")
            again_meta: dict[str, Any] = {}
            again = self.client.chat(messages, max_tokens=self.max_tokens * 2, validate=self._response_ok,
                                     correction=_EXTRACTION_NUDGE, meta=again_meta)
            failures.returned()
            failures.pending()
            calls += 1
            if not again_meta.get("truncated") or len(again) > len(response):
                response, meta = again, again_meta
        if meta.get("truncated"):
            stats["truncated"] = int(stats.get("truncated", 0)) + 1
        return response, calls

    def _absorb(self, response: str, entities: list[dict[str, Any]], relations: list[dict[str, Any]],
                stats: dict[str, int]) -> None:
        ents, rels, s = parse_records(response, self.schema, invert=False)
        entities.extend(ents)
        relations.extend(rels)
        for k, v in s.items():
            if k in ("unit_kind", "unit_kind_explicit"):
                stats.setdefault(k, v)       # the first round's verdict wins; gleaning rounds do not override it
            else:
                stats[k] = stats.get(k, 0) + v
