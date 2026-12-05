"""An uploaded label file keeps the corpus examples of the version it revises, where they still fit its labels
(governance foundation, item 3): the upload used to get no examples, and extraction fell back to the generic ones."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kb_pipeline import db, discovery, ontology
from kb_pipeline.graph import prompts, schema_flow

TYPES = [{"name": "customer", "is_a": "agent", "description": "A buyer."},
         {"name": "order", "is_a": "event", "description": "A purchase order."}]
PLACES = {"name": "places", "description": "The customer placed the order.", "source_parents": ["customer"],
          "target_parents": ["order"]}


def example(n, records, text="Acme places order 7."):
    body = "\n##\n".join(['("unit"<|>body<|>sample from this corpus)', *records]) + "\n" + prompts.COMPLETION_DELIMITER
    return (f"Example {n}:\nEntity_types: customer, order\nPredicates: places\nDocument: (sample)\n"
            f"Document date: (unknown)\nSection: (sample)\nText:\n{text}\n######################\nOutput:\n{body}")


ACME = '("entity"<|>Acme<|>customer<|>A buyer.<|>instance)'
ORDER = '("entity"<|>Order 7<|>order<|>An order.<|>instance)'
PLACED = '("relationship"<|>Acme<|>Order 7<|>places<|>Acme placed order 7.<|>7<|><|>{}' + ")"
GOOD = example(1, [ACME, ORDER, PLACED], text="Acme places order 7.\n")         # a sample may end in a blank line
OLD_TYPE = example(2, ['("entity"<|>Beta<|>supplier<|>A seller.<|>instance)', ORDER])
EXAMPLES = GOOD + "\n\n######################\n" + OLD_TYPE


def model(types=TYPES, predicates=(PLACES,)):
    return ontology.normalize_model({"types": list(types), "predicates": list(predicates), "profile": {"axis": "none"}})[0]


def test_examples_are_kept_where_the_labels_still_have_what_they_use():
    kept, report = schema_flow.fit_examples(EXAMPLES, model())
    assert report == {"kept": 1, "dropped": 1, "problems": ["entity type 'supplier'"]}
    assert kept.startswith("Example 1:\nEntity_types: customer, order\nPredicates: places") and PLACED in kept
    # a type added: the example stays, and its menu lists the new type
    wider, report = schema_flow.fit_examples(GOOD, model(types=TYPES + [{"name": "region", "is_a": "entity",
                                                                          "description": "A sales region."}]))
    assert report["kept"] == 1 and "Entity_types: customer, order, region" in wider
    # the relation's predicate removed, or its ends no longer allowed: the example would teach what is gone
    assert schema_flow.fit_examples(GOOD, model(predicates=()))[1]["problems"] == ["predicate 'places'"]
    turned = {**PLACES, "source_parents": ["order"], "target_parents": ["customer"]}
    assert schema_flow.fit_examples(GOOD, model(predicates=(turned,)))[1]["problems"] == [
        "relation 'places' between customer and order"]


@pytest.fixture
def library(tmp_path):
    state = tmp_path / "s.db"
    db.init_db(state)
    linkml = ontology.to_linkml(model(), name="kb_x", version="v1")
    config = {"graph_schema_versions": [{"id": "v2", "linkml": linkml, "examples": ""},
                                        {"id": "v1", "linkml": linkml, "examples": EXAMPLES}],
              "graph_schema_active": "v2"}
    with db.connect(state) as con:
        con.execute("INSERT INTO kb_sources(kb_id, collection, source_root, status, first_seen_at, last_seen_at, config_json) "
                    "VALUES ('kb_x', 'kb_x', 'lib', 'active', 1, 1, ?)", (json.dumps(config, ensure_ascii=False),))
        con.commit()
    settings = SimpleNamespace(state_db=state, mirror_root=tmp_path)
    source = discovery.build_source(Path(tmp_path), "lib", config, kb_id="kb_x", collection="kb_x")
    return settings, source


def upload(library, version, **kw):
    settings, source = library
    text = ontology.dump_linkml(ontology.to_linkml(model(), name="kb_x", version=version))
    out = schema_flow.register_uploaded_schema(settings, source, text, adopt=True, **kw)
    with db.connect(settings.state_db) as con:
        config = discovery.get_config(con, "kb_x")
        row = con.execute("SELECT * FROM kb_sources").fetchone()
    return out, discovery.source_from_row(settings.mirror_root, row), config


def prompt(source):
    from kb_pipeline.graph.build import extraction_schema_for
    from kb_pipeline.graph.extract import render_extract_prompt

    return render_extract_prompt("Zeta places order 9.", section="S", schema=extraction_schema_for(source),
                                 document="d", unit_kind="body")


def test_an_upload_of_an_exported_version_carries_its_fitting_examples_into_the_prompt(library):
    """The file names version v1 (exported from this library, then revised): v1's examples that fit go with it,
    and after adoption they are what the extraction prompt shows, not the generic examples."""
    out, source, config = upload(library, "v1")
    assert out["examples"] == {"kept": 1, "dropped": 1, "problems": ["entity type 'supplier'"], "from": "v1"}
    assert config["graph_examples"].startswith("Example 1:") and PLACED in config["graph_examples"]
    text = prompt(source)
    assert PLACED in text and prompts.DEFAULT_EXAMPLES.strip()[:200] not in text


def test_a_file_from_elsewhere_revises_the_version_in_effect(library):
    out, source, config = upload(library, "")          # no version named: the active v2, which has none
    assert out["examples"]["from"] == "v2" and out["examples"]["kept"] == 0
    assert prompts.DEFAULT_EXAMPLES.strip()[:200] in prompt(source)


def test_examples_given_with_the_upload_are_used_or_refused(library):
    out, source, config = upload(library, "v1", examples=GOOD)
    assert out["examples"] == {"given": True} and config["graph_examples"] == GOOD.strip()
    with pytest.raises(ontology.SchemaError, match="supplier"):
        upload(library, "v1", examples=OLD_TYPE)
    out, source, config = upload(library, "v1", examples="")            # none wanted: the generic examples
    assert not config.get("graph_examples")
    assert prompts.DEFAULT_EXAMPLES.strip()[:200] in prompt(source)


def test_a_relation_whose_end_the_example_lists_no_entity_for_is_kept():
    """Examples list at most 12 entities and up to 12 relations, so an end may have no entity record: it was read as
    having no type, and an unchanged re-upload lost such examples (review of item 3)."""
    unlisted = example(1, [ACME, '("relationship"<|>Acme<|>Order 9<|>places<|>Acme placed order 9.<|>7<|><|>{})'])
    assert schema_flow.fit_examples(unlisted, model())[1] == {"kept": 1, "dropped": 0, "problems": []}


def test_examples_the_labels_leave_as_they_were_stay_byte_for_byte():
    """The examples' text is part of the extraction cache's fingerprint: re-uploading the same labels (to make a
    constraint hard, say) must not rewrite them, or every unit is extracted again."""
    plain = [{**TYPES[0]}, {"name": "order", "is_a": "entity", "description": "A purchase order."}]   # no event: no core predicates
    reordered = GOOD.replace("Entity_types: customer, order", "Entity_types: order, customer")
    assert schema_flow.fit_examples(GOOD, model(types=plain))[0] == GOOD
    assert schema_flow.fit_examples(reordered, model(types=plain))[0] == reordered
    hard = model(types=plain, predicates=({**PLACES, "hard": True},))
    assert schema_flow.fit_examples(EXAMPLES, hard)[0] == GOOD
