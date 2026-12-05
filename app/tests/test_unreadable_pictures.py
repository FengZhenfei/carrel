"""A picture inside a document that the parse cannot read: the recogniser names a file that did not come with its
result, or the file is there and cannot be decoded (a vector drawing, damaged bytes). Such a picture used to leave no
trace: an item without text was dropped, its caption with it, and a block whose file could not be opened yielded no
chunk. Its caption and text are now kept and the chunk check counts the picture. Nothing is written in its place, and
a picture that leaves nothing but the count changes nothing else: the document's blocks and chunks are the ones that
are built without it."""
import base64
import io
import zipfile
from pathlib import Path
from unittest import mock

import pymupdf
import pytest
from PIL import Image

from kb_pipeline.chunking.chunker import blocks_to_chunks
from kb_pipeline.chunking.diagnose import chunk_diagnostics
from kb_pipeline.parsers import docx_enhanced, mineru_docx, mineru_pdf, mineru_pptx, pdf_enhanced, pptx_enhanced, visual_blocks
from kb_pipeline.parsers.errors import NonRetryableParseError
from kb_pipeline.parsers.mineru_pdf import MinerUServiceError, missing_picture_file
from kb_pipeline.parsers.visual_blocks import vlm_failure_summary

ROUTE = dict(mineru_url="http://x", vlm_base_url="http://x/v1", vlm_api_key="k", vlm_model_id="m", vlm_concurrency=1)
# long enough to be a chunk of its own: a short slide text is packed together with the picture that follows it
BODY = ("两个机房互为备份，主链路的带宽是 10G，备用链路的带宽是 1G，主链路中断后三十秒内切换到备用链路，"
        "恢复后由值班人员确认再切回，切换过程中的会话由负载均衡设备保持，所有切换都记入运维日志。")
SLIDE = "TITLE: deck.pptx slide 1\n" + BODY
NOTE = {"key": "images_unreadable", "message": "{n} embedded images could not be read"}
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><rect width="40" height="40"/></svg>'
TITLE = {"type": "text", "text": BODY, "page_idx": 0}
SEEN = {"summary": "一张示意图", "facts": ["两个机房互为备份"]}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (320, 240), "teal").save(out, format="PNG")
    return out.getvalue()


def parse_deck(tmp_path, content, images=None, described=None):
    """The whole PowerPoint route on a made-up recogniser result: reader, slide merge, picture description."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    deck = tmp_path / "deck.pptx"
    with zipfile.ZipFile(deck, "w") as z:
        z.writestr("ppt/presentation.xml", "<p/>")
    asked = []

    def describe(jobs, **_):
        asked.extend(Path(job[1]).name for job in jobs)
        return {job[0]: dict(described or SEEN) for job in jobs}

    with mock.patch.object(mineru_pptx, "call_mineru_sync", return_value={"content_list": content, "images": images or {}}), \
            mock.patch.object(visual_blocks, "caption_images_parallel", describe):
        blocks = pptx_enhanced.parse_pptx_enhanced(**ROUTE, path=deck, cache_dir=tmp_path / "cache")
    return blocks, asked


def parse_pdf(tmp_path, content, *, pages=1, draw=None, images=None):
    """The whole PDF route on a made-up recogniser result for a real file of that many pages."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "a.pdf"
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    if draw:
        draw(doc[0])
    doc.save(path)
    doc.close()
    payload = {"content_list": content, "md_content": "", "images": images or {}}
    with mock.patch.object(mineru_pdf, "call_mineru_sync", return_value=payload), \
            mock.patch.object(visual_blocks, "caption_images_parallel", lambda jobs, **_: {job[0]: dict(SEEN) for job in jobs}):
        return pdf_enhanced.parse_pdf_enhanced(**ROUTE, path=path, cache_dir=tmp_path / "cache")


def parse_word(tmp_path, content, media=()):
    """The whole Word route on a made-up recogniser result for a file that holds these pictures."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "a.docx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/note.txt", "")
        for name in media:
            z.writestr("word/media/" + name, png() if name.endswith(".png") else b"a vector drawing")
    with mock.patch.object(mineru_docx, "call_mineru_sync", return_value={"content_list": content}), \
            mock.patch.object(visual_blocks, "caption_images_parallel", lambda jobs, **_: {job[0]: dict(SEEN) for job in jobs}):
        return docx_enhanced.parse_docx_enhanced(**ROUTE, path=path, cache_dir=tmp_path / "cache")


def checked(blocks):
    chunks = blocks_to_chunks(kb_id="k", file_key=1, content_version="v", parser_profile="p", blocks=blocks,
                              max_tokens=400, overlap_tokens=80)
    return chunks, chunk_diagnostics(chunks, max_tokens=400, blocks=blocks)


def note_of(diag):
    return next((r for r in diag["reasons"] if r["key"] == "images_unreadable"), None)


def counted(blocks):
    return (note_of(checked(blocks)[1]) or {"params": [0]})["params"][0]


def texts(blocks):
    return [c.text for c in checked(blocks)[0]]


def pictures(blocks):
    return [b for b in blocks if b.block_type in {"image", "chart"}]


def unread(blocks):
    """The blocks that stand for a picture the recogniser named without delivering its file."""
    return [b for b in blocks if b.block_id.startswith("mineru-unread-picture-")]


def gone(name="images/gone.jpg", **more):
    return {"type": "image", "img_path": name, **more}


def rows(*cells):
    return "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in cells) + "</table>"


# ---------------------------------------------------------------- the file named by the recogniser is not there
def test_a_picture_whose_file_is_missing_is_counted_and_puts_nothing_in_the_index(tmp_path):
    blocks, asked = parse_deck(tmp_path, [TITLE, {"type": "image", "img_path": "images/gone.png", "page_idx": 0}])
    [picture] = pictures(blocks)
    assert unread(blocks) == [picture] and blocks[-1] is picture       # after the document's blocks
    assert (picture.text, picture.caption, picture.title, picture.visual_ref) == ("", None, None, None)
    assert (picture.page_idx, picture.slide_idx, picture.bbox) == (None, None, None)      # it stands nowhere
    assert picture.metadata["vlm_skip_reason"] == "missing_image" and picture.metadata["named_file"] == "images/gone.png"
    chunks, diag = checked(blocks)
    assert [c.text for c in chunks] == [SLIDE]        # no file name, no stand-in sentence
    assert note_of(diag) == {**NOTE, "message": "1 embedded images could not be read", "params": [1]}
    assert diag["stats"]["images_unreadable"] == 1 and asked == []
    assert vlm_failure_summary(blocks) == {"visual_blocks": 0, "vlm_failed": 0}      # not a picture the model failed on


def test_the_caption_of_a_picture_whose_file_is_missing_is_kept(tmp_path):
    blocks, _ = parse_deck(tmp_path, [TITLE, {"type": "image", "img_path": "images/gone.png",
                                              "image_caption": ["图 2 双机房拓扑"], "page_idx": 0}])
    kept, mark = pictures(blocks)
    assert (kept.caption, kept.slide_idx, kept.visual_ref) == ("图 2 双机房拓扑", 1, None) and "vlm_skip_reason" not in kept.metadata
    assert unread(blocks) == [mark]
    chunks, diag = checked(blocks)
    assert [c.text for c in chunks] == [SLIDE, "CAPTION: 图 2 双机房拓扑"]    # used to be lost
    assert note_of(diag)["params"] == [1]


def test_the_text_of_a_picture_whose_file_is_missing_is_kept_and_the_picture_is_counted(tmp_path):
    item = {"type": "chart", "img_path": "images/gone.png", "text": "机房 A 到机房 B 的链路带宽", "page_idx": 0}
    blocks, _ = parse_deck(tmp_path, [TITLE, item])
    kept, mark = pictures(blocks)
    assert (kept.block_type, kept.text) == ("chart", "机房 A 到机房 B 的链路带宽") and mark.block_type == "chart"
    chunks, diag = checked(blocks)
    assert [c.text for c in chunks] == [SLIDE, "机房 A 到机房 B 的链路带宽"] and note_of(diag)["params"] == [1]   # the count is new
    # the block that was kept before is the block that is kept now, to the last mark
    before, _ = parse_deck(tmp_path / "before", [TITLE, {**item, "type": "chart", "img_path": ""}])
    assert (kept.block_id, kept.metadata["source_type"]) == (before[-1].block_id, before[-1].metadata["source_type"])
    assert set(kept.metadata) == set(before[-1].metadata)


# ---------------------------------------------------------------- the file is there and cannot be decoded
def test_a_picture_that_cannot_be_decoded_is_counted_and_not_sent_to_the_model(tmp_path):
    content = [TITLE, {"type": "image", "img_path": "images/drawing.svg", "page_idx": 0},
               {"type": "image", "img_path": "images/photo.png", "page_idx": 0}]
    blocks, asked = parse_deck(tmp_path, content, {"drawing.svg": b64(SVG), "photo.png": b64(png())})
    drawing, photo = pictures(blocks)
    assert drawing.metadata["vlm_skip_reason"] == "unreadable_image" and Path(drawing.visual_ref).name == "drawing.svg"
    assert asked == ["photo.png"] and "vlm_skip_reason" not in photo.metadata and unread(blocks) == []
    chunks, diag = checked(blocks)
    assert [c.text for c in chunks] == [SLIDE, "VISUAL SUMMARY: 一张示意图\nFACTS: 两个机房互为备份"]    # nothing stands in for the drawing
    assert note_of(diag)["params"] == [1]


def test_every_place_a_picture_stands_is_counted_once(tmp_path):
    # the same drawing on three slides, a damaged file on one, a missing file on another
    content = [{"type": "text", "text": f"第 {n + 1} 页。" + BODY, "page_idx": n} for n in range(3)]
    content += [{"type": "image", "img_path": "images/logo.svg", "page_idx": n} for n in range(3)]
    content += [{"type": "image", "img_path": "images/broken.png", "image_caption": ["图 3 损坏的截图"], "page_idx": 1},
                {"type": "image", "img_path": "images/gone.png", "page_idx": 2}]
    blocks, asked = parse_deck(tmp_path, content, {"logo.svg": b64(SVG), "broken.png": b64(b"\x89PNG\r\n\x1a\nnot a picture")})
    chunks, diag = checked(blocks)
    assert note_of(diag) == {**NOTE, "message": "5 embedded images could not be read", "params": [5]} and asked == []
    assert sorted(c.text for c in chunks if c.block.block_type == "image") == ["CAPTION: 图 3 损坏的截图"]


def test_the_same_missing_picture_on_several_slides_is_counted_on_each(tmp_path):
    content = [{"type": "text", "text": f"第 {n + 1} 页。" + BODY, "page_idx": n} for n in range(3)]
    content += [{"type": "image", "img_path": "images/logo.png", "page_idx": n} for n in range(3)]
    blocks, _ = parse_deck(tmp_path, content)
    assert counted(blocks) == 3 and [b.block_id for b in unread(blocks)] == [f"mineru-unread-picture-{n:05d}" for n in (1, 2, 3)]


# ---------------------------------------------------------------- what is not such a picture
def test_a_picture_that_is_read_gets_no_note(tmp_path):
    blocks, asked = parse_deck(tmp_path, [TITLE, {"type": "image", "img_path": "images/photo.png",
                                                  "image_caption": ["图 1 机房照片"], "page_idx": 0}], {"photo.png": b64(png())})
    [picture] = pictures(blocks)
    assert asked == ["photo.png"] and picture.metadata["vlm_status"] == "success"
    chunks, diag = checked(blocks)
    assert note_of(diag) is None and diag["stats"]["images_unreadable"] == 0
    assert [c.text for c in chunks] == [SLIDE, "CAPTION: 图 1 机房照片\nVISUAL SUMMARY: 一张示意图\nFACTS: 两个机房互为备份"]


def test_a_picture_the_model_says_nothing_about_is_another_note(tmp_path):
    blocks, _ = parse_deck(tmp_path, [TITLE, {"type": "image", "img_path": "images/photo.png", "page_idx": 0}],
                           {"photo.png": b64(png())}, described={"summary": ""})
    _, diag = checked(blocks)
    assert note_of(diag) is None and {r["key"] for r in diag["reasons"]} == {"visual_output_empty"}


def test_a_table_or_an_item_that_names_no_file_is_not_a_missing_picture(tmp_path):
    table = {"type": "table", "table_body": rows(["链路", "带宽"], ["A-B", "10G"]),
             "img_path": "images/table-crop.png", "page_idx": 0}          # the crop of a table is not a picture of the document
    content = [TITLE, table, {"type": "image", "img_path": "", "image_caption": ["图 4"], "page_idx": 0},
               {"type": "image", "page_idx": 0}]
    blocks, _ = parse_deck(tmp_path, content)
    assert [b.block_type for b in blocks] == ["slide", "table"] and note_of(checked(blocks)[1]) is None
    assert missing_picture_file(table, "table", None) == ""
    assert missing_picture_file({"img_path": "a.png"}, "image", "/cache/a.png") == ""
    assert missing_picture_file({"image_path": " a.png "}, "figure", None) == "a.png"
    assert missing_picture_file({"img_path": "a.png"}, "table_image", None) == ""          # read as a table by the readers
    assert missing_picture_file({"img_path": None, "path": "b.emf"}, "chart", None) == "b.emf"


# ---------------------------------------------------------------- nothing else changes: the three routes
PAGE_ONE = [
    {"type": "text", "text": "第 1 章 概述", "text_level": 1, "page_idx": 0, "bbox": [100, 80, 900, 110]},
    {"type": "text", "text": "系统由采集、传输、存储三部分组成，采集端每五秒上报一次读数，传输走专线，存储保留三年。",
     "page_idx": 0, "bbox": [100, 420, 900, 480]},
    {"type": "text", "text": "注：读数以设备本地时间为准。", "page_idx": 0, "bbox": [100, 485, 900, 498]},
    {"type": "table", "table_body": rows(["型号", "额定电流", "线径"], ["A-10", "10 A", "1.5 mm"], ["A-16", "16 A", "2.5 mm"]),
     "page_idx": 0, "bbox": [100, 500, 900, 950]},
]
PAGE_TWO = [{"type": "table", "table_body": rows(["A-25", "25 A", "4 mm"], ["A-32", "32 A", "6 mm"]),
             "page_idx": 1, "bbox": [100, 120, 900, 300]}]
WORD = [{"type": "text", "text": "第二章 外形尺寸", "text_level": 1},
        {"type": "text", "text": "第三章 维护", "text_level": 1},
        {"type": "text", "text": "每月清洁一次进风口滤网，每年更换一次电池，更换时先断开电源并等待指示灯熄灭。"}]
SLIDES = [TITLE, {"type": "text", "text": "第 2 页。" + BODY, "page_idx": 1}]
DOCUMENTS = {
    # (the route, the document, the same document with pictures whose file is missing, how many of them)
    "pdf": (lambda tmp, content: parse_pdf(tmp, content, pages=2), PAGE_ONE + PAGE_TWO,
            [PAGE_ONE[0], gone(page_idx=0, bbox=[100, 130, 900, 400]), PAGE_ONE[1], gone(page_idx=0, bbox=[100, 482, 900, 484]),
             *PAGE_ONE[2:], gone("images/logo.jpg", page_idx=1, bbox=[100, 30, 300, 90]), *PAGE_TWO], 3),
    "word": (lambda tmp, content: parse_word(tmp, content, ["image1.png"]), WORD,
             [WORD[0], gone("images/outline.svg"), WORD[1], gone("images/part.emf"), WORD[2]], 2),
    "deck": (lambda tmp, content: parse_deck(tmp, content)[0], SLIDES,
             [SLIDES[0], gone(page_idx=0), gone(page_idx=1), SLIDES[1], gone("images/last.jpg", page_idx=1)], 3),
}


def shape(blocks):
    """Everything the chunker and the index take from a block."""
    return [(b.block_id, b.block_type, b.text, b.title, b.caption, b.page_idx, b.slide_idx, b.bbox,
             Path(b.visual_ref).name if b.visual_ref else None, b.metadata) for b in blocks]


@pytest.mark.parametrize("kind", DOCUMENTS)
def test_a_missing_picture_without_caption_or_text_leaves_the_document_as_it_was(tmp_path, kind):
    """A heading above such a picture stays with its text, a table continued on the next page is still joined, a
    note line stays with its paragraph, and every block keeps its number: the items were dropped before, and the
    blocks that stand for them now come after the last block and yield no chunk."""
    route, plain, with_pictures, number = DOCUMENTS[kind]
    before, after = route(tmp_path / "before", plain), route(tmp_path / "after", with_pictures)
    assert len(unread(after)) == number and after[-number:] == unread(after) and unread(before) == []
    assert shape(after[:-number]) == shape(before)
    assert [(c.chunk_uid, c.text) for c in checked(after)[0]] == [(c.chunk_uid, c.text) for c in checked(before)[0]]
    assert (counted(before), counted(after)) == (0, number)
    reasons = lambda blocks: sorted(r["key"] for r in checked(blocks)[1]["reasons"] if r["key"] != "images_unreadable")
    assert reasons(after) == reasons(before)


def test_the_heading_above_a_missing_picture_stays_in_the_text(tmp_path):
    # The merge step hands a heading to the picture below it. An empty picture block took the heading with it.
    blocks = parse_word(tmp_path, DOCUMENTS["word"][2], ["image1.png"])
    assert texts(blocks)[0] == "第二章 外形尺寸\n第三章 维护\n" + WORD[2]["text"]
    blocks = parse_pdf(tmp_path / "pdf", [PAGE_ONE[0], gone(page_idx=0, bbox=[100, 130, 900, 400]), PAGE_ONE[1]])
    assert texts(blocks) == ["第 1 章 概述\n" + PAGE_ONE[1]["text"]] and counted(blocks) == 1


def test_a_table_continued_after_a_missing_picture_is_still_joined(tmp_path):
    blocks = parse_pdf(tmp_path, [PAGE_ONE[3], gone("images/logo.jpg", page_idx=1, bbox=[100, 30, 300, 90]), *PAGE_TWO], pages=2)
    [table] = [b for b in blocks if b.block_type == "table"]
    assert [line.split("|")[1].strip() for line in table.text.splitlines()] == ["型号", "---", "A-10", "A-16", "A-25", "A-32"]
    assert counted(blocks) == 1


# ---------------------------------------------------------------- the check of the text layer is not weakened
def chinese_under_the_picture(page):
    page.insert_text((100, 100), "Network plan 2026", fontname="helv", fontsize=14)
    for n, line in enumerate(["主链路带宽十吉比特，备用链路带宽一吉比特。", "主链路中断后三十秒内切换到备用链路。", "恢复后由值班人员确认再切回主链路。"]):
        page.insert_text((120, 300 + 20 * n), line, fontname="china-s", fontsize=11)     # the font is not embedded


HEAD = {"type": "text", "text": "Network plan 2026", "page_idx": 0, "bbox": [160, 100, 500, 125]}
REGION = {"page_idx": 0, "bbox": [150, 330, 900, 420]}


@pytest.mark.parametrize("picture", [gone(**REGION), gone(**REGION, image_caption=["图 1 链路示意"])], ids=["bare", "with a caption"])
def test_text_under_a_picture_that_was_not_delivered_still_stops_the_parse(tmp_path, picture):
    """Text of the PDF's text layer inside a picture's region is not held against the recogniser, because the
    description of the picture adds it. A picture without a file is never described."""
    with pytest.raises(NonRetryableParseError, match="text layer lost"):
        parse_pdf(tmp_path, [HEAD, picture], draw=chinese_under_the_picture)
    with pytest.raises(NonRetryableParseError, match="text layer lost"):                # as without the item
        parse_pdf(tmp_path / "without", [HEAD], draw=chinese_under_the_picture)


def test_text_under_a_picture_that_was_delivered_is_left_to_its_description(tmp_path):
    blocks = parse_pdf(tmp_path, [HEAD, gone("images/plan.png", **REGION)], draw=chinese_under_the_picture,
                       images={"plan.png": b64(png())})
    assert [b.metadata.get("vlm_status") for b in pictures(blocks)] == ["success"] and counted(blocks) == 0
    # a picture block without a file that has text of its own was kept before and still counts as a region
    blocks = parse_pdf(tmp_path / "text", [HEAD, {**gone(**REGION), "type": "chart", "text": "链路带宽对比"}], draw=chinese_under_the_picture)
    assert [b.text for b in pictures(blocks)[:1]] == ["链路带宽对比"] and counted(blocks) == 1


# ---------------------------------------------------------------- a document with nothing usable still fails as before
def test_a_deck_with_nothing_but_missing_pictures_is_still_refused(tmp_path):
    with pytest.raises(MinerUServiceError, match="MinerU returned no usable PPTX blocks"):
        parse_deck(tmp_path, [{"type": "image", "img_path": "images/gone.png", "page_idx": 0},
                              {"type": "image", "img_path": "images/gone-too.png", "page_idx": 1}])


def test_a_pdf_or_a_word_file_with_nothing_but_missing_pictures_still_yields_no_block(tmp_path):
    # parse_job turns "no block" into the failure "parser returned no blocks"; that is how it was and how it stays
    assert parse_pdf(tmp_path / "pdf", [gone(page_idx=0, bbox=[50, 100, 500, 400])]) == []
    assert parse_word(tmp_path / "word", [gone(), gone("images/b.emf")]) == []


def test_a_deck_with_nothing_but_undecodable_pictures_still_yields_no_chunk(tmp_path):
    # parse_job turns "no chunk" into the failure "chunker returned no chunks"; that is how it was and how it stays
    blocks, _ = parse_deck(tmp_path, [{"type": "image", "img_path": "images/drawing.svg", "page_idx": 0}], {"drawing.svg": b64(SVG)})
    chunks, _ = checked(blocks)
    assert len(blocks) == 1 and chunks == []


def test_a_caption_alone_makes_a_deck_a_document(tmp_path):
    blocks, _ = parse_deck(tmp_path, [{"type": "image", "img_path": "images/gone.png", "image_caption": ["图 1 总体架构"], "page_idx": 0}])
    chunks, diag = checked(blocks)
    assert [c.text for c in chunks] == ["CAPTION: 图 1 总体架构"] and note_of(diag)["params"] == [1]


# ---------------------------------------------------------------- the PDF reader
def pdf_blocks(tmp_path, content, markdown="", **more):
    payload = {"content_list": content, "md_content": markdown}
    with mock.patch.object(mineru_pdf, "call_mineru_sync", return_value=payload):
        return mineru_pdf.mineru_pdf_blocks(mineru_url="http://x", path=tmp_path / "a.pdf", cache_dir=tmp_path / "c", **more)


def test_the_pdf_reader_keeps_the_caption_and_hands_the_pictures_over(tmp_path):
    content = [{"type": "text", "text": "第 1 章 概述", "page_idx": 0, "text_level": 1, "bbox": [50, 50, 500, 80]},
               gone(image_caption=["图 1-1 系统框图"], page_idx=0, bbox=[50, 100, 500, 400]),
               gone("images/gone-too.jpg", page_idx=1, bbox=[50, 100, 500, 400]),
               {"type": "text", "text": "系统由三部分组成。", "page_idx": 1, "bbox": [50, 420, 500, 450]}]
    handed = []
    blocks = pdf_blocks(tmp_path, content, unread_pictures=handed)
    assert [(b.block_type, b.caption, b.visual_ref, b.page_idx) for b in blocks] == [
        ("title", None, None, 1), ("image", "图 1-1 系统框图", None, 1), ("text", None, None, 2)]
    assert [b.metadata["named_file"] for b in handed] == ["images/gone.jpg", "images/gone-too.jpg"] and unread(blocks) == []
    assert shape(pdf_blocks(tmp_path / "unasked", content)) == shape(blocks)          # a caller that does not ask gets the same blocks
    chunks, diag = checked(blocks + handed)
    assert "CAPTION: 图 1-1 系统框图" in "\n".join(c.text for c in chunks) and note_of(diag)["params"] == [2]


def test_two_missing_pictures_at_one_place_are_two_pictures(tmp_path):
    # without a region the items differ in nothing but the file they name
    body = {"type": "text", "text": "系统由三部分组成。", "page_idx": 0, "bbox": [50, 420, 500, 450]}
    handed = []
    blocks = pdf_blocks(tmp_path, [body, gone("images/a.jpg", image_caption=["图 1 正面"], page_idx=0),
                                   gone("images/b.jpg", image_caption=["图 2 背面"], page_idx=0)], unread_pictures=handed)
    assert [b.caption for b in blocks] == [None, "图 1 正面", "图 2 背面"] and len(handed) == 2       # the second caption was folded away
    handed = []
    assert len(pdf_blocks(tmp_path / "bare", [body, gone("images/a.jpg", page_idx=0), gone("images/b.jpg", page_idx=0)],
                          unread_pictures=handed)) == 1 and len(handed) == 2
    # the same item twice is one picture, as it is one block for every other kind of item
    handed = []
    twice = gone("images/a.jpg", image_caption=["图 1 正面"], page_idx=0, bbox=[50, 100, 500, 400])
    assert [b.caption for b in pdf_blocks(tmp_path / "twice", [body, twice, dict(twice)], unread_pictures=handed)] == [None, "图 1 正面"]
    assert len(handed) == 1


def test_a_pdf_result_with_nothing_but_missing_pictures_falls_back_as_before(tmp_path):
    content = [gone(page_idx=0, bbox=[50, 100, 500, 400])]
    assert pdf_blocks(tmp_path, content) == []
    handed = []
    [fallback] = pdf_blocks(tmp_path, content, markdown="扫描件的说明文字。", unread_pictures=handed)
    assert fallback.text == "扫描件的说明文字。" and len(handed) == 1


# ---------------------------------------------------------------- the Word reader and its own reading of the pictures
def test_the_word_reader_keeps_the_caption_and_hands_the_pictures_over(tmp_path):
    content = [{"type": "text", "text": "安装步骤如下。"}, gone("images/gone.png", image_caption=["图 2 接线示意"]), gone("images/gone-too.png")]
    handed = []
    with mock.patch.object(mineru_docx, "call_mineru_sync", return_value={"content_list": content}):
        blocks = mineru_docx.mineru_docx_blocks(mineru_url="http://x", path=tmp_path / "a.docx", cache_dir=tmp_path / "c", unread_pictures=handed)
        nothing = mineru_docx.mineru_docx_blocks(mineru_url="http://x", path=tmp_path / "a.docx", cache_dir=tmp_path / "c2", unread_pictures=[])
    assert [(b.block_type, b.caption, b.block_id) for b in blocks] == [
        ("text", None, "mineru-docx-text-00001"), ("image", "图 2 接线示意", "mineru-docx-image-00002")]
    assert len(handed) == 2 and len(nothing) == 2


WIRING = [{"type": "text", "text": "接线方式见下面两张图，图中标出了各端子的编号和线径，安装前请逐一核对。"},
          gone("images/logo.png"), gone("images/wiring-1.emf", image_caption=["图 1 主回路接线"]), gone("images/wiring-2.emf")]


@pytest.mark.parametrize("media, number", [
    (["image1.png", "image2.emf", "image3.emf"], 2),      # the raster picture was read from the file, the drawings were not
    (["image2.emf", "image3.emf"], 3),                    # nothing could be read from the file
    ([], 3),
], ids=["one read", "none readable", "no pictures in the file"])
def test_word_pictures_read_from_the_file_itself_are_not_reported_but_the_others_are(tmp_path, media, number):
    """When none of the recogniser's pictures has a file, the Word route reads the raster pictures out of the document.
    A picture named as one of those kinds is in the index then; a drawing it cannot read is still reported."""
    blocks = parse_word(tmp_path, WIRING, media)
    assert counted(blocks) == number
    read = [b for b in blocks if b.block_id.startswith("docx-image-")]
    assert len(read) == sum(name.endswith(".png") for name in media)
    assert "CAPTION: 图 1 主回路接线" in "\n".join(texts(blocks))               # kept where it stands, read or not


def test_word_pictures_that_were_all_read_from_the_file_leave_no_note(tmp_path):
    content = [WIRING[0], gone("images/a.png", image_caption=["图 1 主回路接线"]), gone("images/b.jpeg")]
    blocks = parse_word(tmp_path, content, ["image1.png", "image2.png"])
    assert counted(blocks) == 0 and unread(blocks) == [] and "CAPTION: 图 1 主回路接线" in "\n".join(texts(blocks))


def test_a_word_picture_that_came_with_its_file_keeps_the_others_reported(tmp_path):
    # the route reads the file itself only when the recogniser delivered no picture at all
    content = [WIRING[0], gone("images/here.png"), gone("images/gone.png")]
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "a.docx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/media/image1.png", png())
        z.writestr("word/media/image2.png", png())
    with mock.patch.object(mineru_docx, "call_mineru_sync", return_value={"content_list": content, "images": {"here.png": b64(png())}}), \
            mock.patch.object(visual_blocks, "caption_images_parallel", lambda jobs, **_: {job[0]: dict(SEEN) for job in jobs}):
        blocks = docx_enhanced.parse_docx_enhanced(**ROUTE, path=path, cache_dir=tmp_path / "cache")
    assert counted(blocks) == 1 and not any(b.block_id.startswith("docx-image-") for b in blocks)
