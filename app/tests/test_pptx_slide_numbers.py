"""The recogniser numbers the items of a presentation with page_idx: the slide's position counted from 0, and a slide
that yields no item still takes its number. So the slide of an item is page_idx + 1. It used to be guessed from the
smallest number seen, which put every citation of a deck one slide early when its first slide was empty. The tests of
the first group fail on the code before the fix; the second group pins what must not have changed."""
import base64
import io
import random
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image

from kb_pipeline.chunking.chunker import blocks_to_chunks
from kb_pipeline.parsers import mineru_pptx
from kb_pipeline.parsers.mineru_pptx import meaningful_item, normalize_pptx_slide_indexes, raw_page
from kb_pipeline.pipeline.parse_job import _payload_for_chunk
from kb_search.text import place


def slides_of(content):
    numbers = normalize_pptx_slide_indexes(content)
    return [numbers[idx] for idx in range(len(content))]


def earlier_rule(content):
    """The rule before the fix, kept word for word: one start of the count for the whole deck, guessed."""
    raw_pages = [raw_page(item) for item in content]
    numeric_pages = [page for page in raw_pages if page is not None]
    if not numeric_pages:
        return [None for _ in content]
    first_numeric_idx = next((idx for idx, page in enumerate(raw_pages) if page is not None), None)
    has_leading_none = first_numeric_idx is not None and any(
        meaningful_item(item) and raw_pages[idx] is None for idx, item in enumerate(content[:first_numeric_idx])
    )
    min_page = min(numeric_pages)
    if min_page == 0:
        offset = 1
    elif min_page == 1 and has_leading_none:
        offset = 1
    else:
        offset = 0
    result = []
    current_slide = 1 if has_leading_none else None
    for page in raw_pages:
        if page is not None:
            current_slide = page + offset
        result.append(current_slide)
    return result


# ---------------------------------------------------------------- what the fix changes
def test_a_deck_whose_first_slide_is_empty_keeps_its_slide_numbers():
    # nothing on slide 1, so the first item the recogniser returns is numbered 1
    content = [{"type": "text", "text": "议程", "page_idx": 1}, {"type": "text", "text": "背景", "page_idx": 2},
               {"type": "image", "img_path": "a.png", "page_idx": 2}]
    assert slides_of(content) == [2, 3, 3]
    assert earlier_rule(content) == [1, 2, 2]             # one slide early, the whole deck


def test_empty_slides_in_a_row_and_in_the_middle_do_not_move_the_others():
    content = [{"type": "text", "text": "一", "page_idx": 3}, {"type": "text", "text": "二", "page_idx": 4},
               {"type": "text", "text": "三", "page_idx": 7}]
    assert slides_of(content) == [4, 5, 8]
    assert earlier_rule(content) == [3, 4, 7]


def test_the_text_and_the_speaker_notes_of_a_slide_get_the_same_number():
    content = [{"type": "text", "text": "方案", "page_idx": 1},
               {"type": "page_footnote", "text": "这一页讲十分钟。", "page_idx": 1},
               {"type": "page_footnote", "text": "这一页只有备注。", "page_idx": 2},
               {"type": "text", "text": "结论", "page_idx": 3}]
    assert slides_of(content) == [2, 2, 3, 4]


def test_an_item_with_page_idx_is_not_moved_by_items_numbered_another_way():
    # page_idx counts from 0. An older key does not say where it starts, and that is guessed from the older keys alone:
    # here "page" starts at 2, so it is read as it stands
    content = [{"type": "text", "text": "a", "page_idx": 1}, {"type": "text", "text": "b", "page": 2},
               {"type": "text", "text": "c", "page_idx": 2}, {"type": "text", "text": "d", "page": 3}]
    assert slides_of(content) == [2, 2, 3, 3]
    # and here "page_no" starts at 0, so it counts from 0; the page_idx item beside it is not touched by that either
    content = [{"type": "text", "text": "a", "page_idx": 4}, {"type": "text", "text": "b", "page_no": 0},
               {"type": "text", "text": "c", "page_no": 1}]
    assert slides_of(content) == [5, 1, 2]
    # an item that carries both is read by page_idx
    assert slides_of([{"type": "text", "text": "a", "page_idx": 2, "page": 9}]) == [3]
    # A deck that mixes the two can be numbered differently from before even where the earlier rule read page_idx
    # as counted from 0: the page_idx of one item used to decide where the older key of another starts counting.
    content = [{"type": "text", "text": "a", "page_idx": 0}, {"type": "text", "text": "b", "page_no": 1}]
    assert (slides_of(content), earlier_rule(content)) == ([1, 1], [1, 2])


def test_items_without_a_number_stay_on_the_slide_before_them():
    content = [{"type": "text", "text": "a", "page_idx": 2}, {"type": "text", "text": "b"},
               {"type": "text", "text": "c", "page_idx": 5}, {"type": "text", "text": "d"}]
    assert slides_of(content) == [3, 3, 6, 6]
    # an item before the first numbered one is placed as before (slide 1); the numbered one is no longer moved by it
    assert slides_of([{"type": "text", "text": "a"}, {"type": "text", "text": "b", "page_idx": 2}]) == [1, 3]


@pytest.mark.parametrize("bad", [-1, "", "x", None, [1]])
def test_a_page_idx_that_cannot_be_a_position_counts_as_no_number(bad):
    content = [{"type": "text", "text": "a", "page_idx": 1}, {"type": "text", "text": "b", "page_idx": bad},
               {"type": "text", "text": "c", "page_idx": 3}]
    assert slides_of(content) == [2, 2, 4]


def png(colour):
    out = io.BytesIO()
    Image.new("RGB", (64, 48), colour).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def cited(tmp_path, content):
    """From the recogniser's result to what a citation shows: (place, kind of block, text) of every chunk."""
    payload = {"content_list": content, "images": {"a.png": png("navy")}}
    with mock.patch.object(mineru_pptx, "call_mineru_sync", return_value=payload):
        blocks = mineru_pptx.mineru_pptx_blocks(mineru_url="http://x", path=tmp_path / "deck.pptx", cache_dir=tmp_path)
    slides = mineru_pptx.aggregate_mineru_slide_blocks(blocks, tmp_path / "deck.pptx")
    chunks = blocks_to_chunks(kb_id="k", file_key=1, content_version="v", parser_profile="p", blocks=slides,
                              max_tokens=400, overlap_tokens=80)
    settings = SimpleNamespace(cache_dir=tmp_path, embedding_model_id="m")
    row = {"kb_id": "k", "file_key": 1, "source_path": "r/deck.pptx", "rel_path": "deck.pptx", "filename": "deck.pptx",
           "dir": "", "content_version": "v", "size": 1, "mtime": 1, "mime_type": "application/vnd.ms-powerpoint"}
    return blocks, [(place(_payload_for_chunk(settings, row, chunk, len(chunks))), chunk.block.block_type, chunk.text)
                    for chunk in chunks]


def deck_from(first):
    """Slide text, speaker notes, a table and a picture, on the slides from position first on."""
    return [
        {"type": "text", "text": "年度计划", "page_idx": first, "text_level": 1},
        {"type": "text", "text": "三个目标和各自的负责人。", "page_idx": first},
        {"type": "page_footnote", "text": "先讲目标，再讲负责人。", "page_idx": first},
        {"type": "table", "table_body": "<table><tr><td>目标</td><td>负责人</td></tr><tr><td>上线</td><td>甲</td></tr></table>",
         "page_idx": first + 1},
        {"type": "image", "img_path": "images/a.png", "image_caption": ["图 1 部署结构"], "page_idx": first + 3},
        {"type": "text", "text": "结论与下一步", "page_idx": first + 4},
    ]


def test_citations_of_a_deck_with_an_empty_first_slide_name_the_right_slides(tmp_path):
    blocks, shown = cited(tmp_path, deck_from(1))
    assert shown == [
        ("slide 2", "slide", "TITLE: deck.pptx slide 2\n年度计划\n三个目标和各自的负责人。\nSPEAKER NOTES:\n先讲目标，再讲负责人。"),
        ("slide 3", "table", "| 目标 | 负责人 |\n| --- | --- |\n| 上线 | 甲 |"),
        ("slide 5", "image", "CAPTION: 图 1 部署结构"),
        ("slide 6", "slide", "TITLE: deck.pptx slide 6\n结论与下一步"),
    ]
    assert [(b.page_idx, b.slide_idx, b.metadata["raw_page"]) for b in blocks] == [
        (2, 2, 1), (2, 2, 1), (2, 2, 1), (3, 3, 2), (5, 5, 4), (6, 6, 5)]        # the recogniser's own number is kept beside it


def test_citations_of_a_deck_that_starts_on_its_first_slide_are_the_ones_they_were(tmp_path):
    blocks, shown = cited(tmp_path, deck_from(0))
    assert shown == [
        ("slide 1", "slide", "TITLE: deck.pptx slide 1\n年度计划\n三个目标和各自的负责人。\nSPEAKER NOTES:\n先讲目标，再讲负责人。"),
        ("slide 2", "table", "| 目标 | 负责人 |\n| --- | --- |\n| 上线 | 甲 |"),
        ("slide 4", "image", "CAPTION: 图 1 部署结构"),
        ("slide 5", "slide", "TITLE: deck.pptx slide 5\n结论与下一步"),
    ]
    assert [b.slide_idx for b in blocks] == earlier_rule(deck_from(0)) == [1, 1, 1, 2, 4, 5]


# ---------------------------------------------------------------- what the fix leaves as it was
def test_a_deck_that_starts_on_its_first_slide_is_numbered_as_before():
    content = [{"type": "text", "text": "封面", "page_idx": 0}, {"type": "image", "img_path": "a.png", "page_idx": 0},
               {"type": "page_footnote", "text": "备注", "page_idx": 1}, {"type": "text", "text": "末页", "page_idx": 6}]
    assert slides_of(content) == earlier_rule(content) == [1, 1, 2, 7]


def test_a_deck_without_any_number_has_no_slide_numbers():
    content = [{"type": "text", "text": "a"}, {"type": "image", "img_path": "a.png"}]
    assert slides_of(content) == earlier_rule(content) == [None, None]
    assert slides_of([]) == []


def test_items_before_the_first_numbered_one_are_placed_as_before():
    # on slide 1 when one of them has content, unknown when none has
    assert slides_of([{"type": "text", "text": "a"}, {"type": "text", "text": "b", "page_idx": 0}]) == [1, 1]
    assert slides_of([{"type": "text"}, {"type": "text", "text": "b", "page_idx": 0}]) == [None, 1]
    for content in ([{"type": "text", "text": "a"}, {"type": "text", "text": "b", "page_idx": 0}],
                    [{"type": "text"}, {"type": "text", "text": "b", "page_idx": 0}]):
        assert slides_of(content) == earlier_rule(content)


def random_item(rng, keys):
    item = {"type": "text"}
    if rng.random() < 0.8:
        item["text"] = "x"
    key = rng.choice(keys)
    if key:
        item[key] = rng.choice([0, 0, 1, 1, 2, 3, 5, "2", ""])
    return item


def test_decks_numbered_only_with_older_keys_are_read_exactly_as_before():
    rng = random.Random(20261203)
    for _ in range(4000):
        content = [random_item(rng, ["page", "page_id", "page_no", None]) for _ in range(rng.randint(0, 7))]
        assert slides_of(content) == earlier_rule(content), content


def test_with_page_idx_only_the_guess_was_right_exactly_when_the_first_slide_had_an_item():
    rng = random.Random(20261204)
    seen_same = seen_moved = 0
    for _ in range(4000):
        content = [random_item(rng, ["page_idx", "page_idx", None]) for _ in range(rng.randint(1, 7))]
        new, old = slides_of(content), earlier_rule(content)
        positions = [item["page_idx"] for item in content if isinstance(item.get("page_idx"), int) or str(item.get("page_idx") or "").isdigit()]
        for item, slide in zip(content, new):
            if str(item.get("page_idx", "")).isdigit():
                assert slide == int(item["page_idx"]) + 1, content
        if positions and min(int(p) for p in positions) == 0:
            assert new == old, content
            seen_same += 1
        elif new != old:
            seen_moved += 1
    assert seen_same > 500 and seen_moved > 500
