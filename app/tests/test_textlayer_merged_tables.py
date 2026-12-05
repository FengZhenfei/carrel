"""The text-layer check (pdf_textlayer.lost_text_pages) and a table the recogniser merged across pages.

The check counts the Chinese characters of the blocks that start on a page against the page's text layer. A table
the recogniser merged stands on its first page with the text of all its parts, so a later page that holds little
besides a part of it had (almost) no block text of its own: when the file draws its Chinese with fonts it does not
embed, the page was reported as "text layer lost" and the whole file was refused, while the same content set as one
table per page was parsed.

A merged table is now counted on each of its pages for the part that page prints. What a later page prints at the
place of a part, that the recogniser read in that part and the table holds, is not looked for on that page; on the
first page the table counts for what its first part holds. The rest of every page is checked as before. The first
tests fail on the code before the change, the others pin what must still stop a parse."""
import pymupdf
import pytest

from kb_pipeline.models import ParsedBlock
from kb_pipeline.parsers import pdf_textlayer as tl
from kb_pipeline.parsers.errors import NonRetryableParseError
from test_marked_table_merges import document, html
from test_table_continuation_text import after_the_label, cells, parsed, printed

FIRST = (30, 40, 540, 320)              # the table on its first page, in points of an A4 page
PART = (30, 40, 540, 130)               # its part on the next page
BELOW = (30, 400, 540, 720)             # text under the part
ON_FIRST = '表格项目运行参数' * 12
ON_PART = '续表温度压力' * 7
UNRELATED = '现场巡检必须核对操作记录' * 5


def pdf(tmp_path, *pages):
    """Pages of (rectangle, text): the text drawn with a Chinese font the file does not embed, or with the
    pymupdf.Font given third, which the file embeds."""
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page()
        for rect, text, *font in items:
            name = 'china-s'
            if font:
                name = font[0].name.replace(' ', '')
                page.insert_font(fontname=name, fontbuffer=font[0].buffer)
            assert page.insert_textbox(pymupdf.Rect(rect), text, fontname=name) >= 0
    path = tmp_path / 'merged.pdf'
    doc.save(path)
    doc.close()
    return path


def place(rect):
    """A rectangle of an A4 page in thousandths of the page, as the recogniser gives a place."""
    return [rect[0] / 595 * 1000, rect[1] / 842 * 1000, rect[2] / 595 * 1000, rect[3] / 842 * 1000]


def merged(text, parts=((1, FIRST, ON_FIRST), (2, PART, ON_PART)), page_end=2, kind='table'):
    """The table as the recogniser merged it, on its first page (text), with the place of every part and what the
    recogniser read there (mineru_pdf: table_part_texts)."""
    metadata = {'source_regions': [{'page': page, 'bbox': place(rect)} for page, rect, _ in parts],
                'table_part_texts': [{'page': page, 'bbox': place(rect), 'text': read} for page, rect, read in parts]}
    if page_end:
        metadata['page_end'] = page_end
    return ParsedBlock('mineru', 'p', 'pdf', kind, text, 't', page_idx=1, bbox=place(FIRST), metadata=metadata)


def words(page, text):
    return ParsedBlock('mineru', 'p', 'pdf', 'text', text, f'w{page}', page_idx=page)


# ---------------------------------------------------------------- what the change adds
def test_a_part_the_table_holds_is_not_taken_for_lost_text(tmp_path):
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, ON_PART)])
    assert tl.lost_text_pages([merged(ON_FIRST + ON_PART)], path) == []


def test_a_short_paragraph_that_came_back_under_a_long_part_is_not_taken_for_lost_text(tmp_path):
    # Before, the paragraph was weighed against all the Chinese of the page, the part's included.
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, ON_PART * 2), (BELOW, UNRELATED[:24])])
    table = merged(ON_FIRST + ON_PART * 2, parts=((1, FIRST, ON_FIRST), (2, PART, ON_PART * 2)))
    assert tl.lost_text_pages([table, words(2, UNRELATED[:24])], path) == []


def test_fewer_characters_of_its_own_than_any_page_needs_do_not_make_a_page_with_a_part_lost(tmp_path):
    # A page counts as having Chinese to lose from MIN_LAYER_CJK characters on; the part does not add to them.
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [((30, 12, 540, 36), UNRELATED[:15]), (PART, ON_PART)])
    assert tl.lost_text_pages([merged(ON_FIRST + ON_PART)], path) == []


def test_a_header_row_a_part_repeats_is_read_on_its_page(tmp_path):
    # The part prints the header again; the recogniser read it there, and the merge kept it once, for the first page.
    head = '设备名称及规格型号主要功能及适用范围'
    path = pdf(tmp_path, [(FIRST, head + ON_FIRST)], [(PART, head + ON_PART)])
    table = merged(head + ON_FIRST + ON_PART, parts=((1, FIRST, head + ON_FIRST), (2, PART, head + ON_PART)))
    assert tl.lost_text_pages([table], path) == []


@pytest.mark.parametrize('later', [None, '安全阀门超过压力时打开'])
def test_the_caption_of_a_table_counts_for_its_page(later, tmp_path):
    # A short table under a long caption, alone or with one row on the next page. The table's chunk holds its caption
    # (chunker.text_for_block): printed on the table's page, it was kept. Before, a caption was not counted, and the
    # table of one page was refused; once the later row no longer stood in for it, so was the other.
    title, rows = '表四年终检修计划及费用预算明细汇总一览说明', '名称说明进水阀门控制冷却水进入'
    path = pdf(tmp_path, [((30, 12, 540, 36), title), (FIRST, rows)], *([[(PART, later)]] if later else []))
    table = merged(rows + (later or ''), parts=((1, FIRST, rows), (2, PART, later)) if later else (),
                   page_end=2 if later else None)
    table.caption = title
    assert tl.lost_text_pages([table], path) == []
    table.caption = None
    assert tl.lost_text_pages([table], path) == [1]                 # a caption the table does not hold is lost text


def test_a_caption_printed_with_a_later_part_only_does_not_make_up_for_text_the_first_page_lost(tmp_path):
    # The caption stands over the part on page 2, where the recogniser read it; page 1 lost a paragraph. The caption
    # counts for page 2, where it is printed, not for page 1.
    title = '表四年终检修计划及费用预算明细汇总一览说明'
    path = pdf(tmp_path, [(FIRST, ON_FIRST[:24]), (BELOW, UNRELATED[:30])], [((30, 12, 540, 36), title), (PART, ON_PART)])
    table = merged(ON_FIRST[:24] + ON_PART, parts=((1, FIRST, ON_FIRST[:24]), (2, (30, 12, 540, 130), title + ON_PART)))
    table.caption = title
    assert tl.lost_text_pages([table], path) == [1]
    assert tl.lost_text_pages([table, words(1, UNRELATED[:30])], path) == []


# ---------------------------------------------------------------- what must still stop the parse
def test_a_page_with_a_part_and_text_of_its_own_is_checked_for_that_text(tmp_path):
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, ON_PART), (BELOW, UNRELATED)])
    assert tl.lost_text_pages([merged(ON_FIRST + ON_PART), words(2, UNRELATED)], path) == []    # it came back
    assert tl.lost_text_pages([merged(ON_FIRST + ON_PART)], path) == [2]                       # it did not
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, ON_PART * 2), (BELOW, UNRELATED)])
    table = merged(ON_FIRST + ON_PART * 2, parts=((1, FIRST, ON_FIRST), (2, PART, ON_PART * 2)))
    assert tl.lost_text_pages([table], path) == [2]                                            # under a long part


@pytest.mark.parametrize('read,text', [
    ('', ON_FIRST),                   # the recogniser read nothing in the part
    ('', ON_FIRST + ON_PART),         # nor there, whatever the table holds
    (ON_PART, ON_FIRST),              # read there, but the table does not hold it
])
def test_a_part_whose_text_was_not_read_into_the_table_is_lost_text(read, text, tmp_path):
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, ON_PART)])
    assert tl.lost_text_pages([merged(text, parts=((1, FIRST, ON_FIRST), (2, PART, read)))], path) == [2]


def test_a_part_the_recogniser_lost_is_not_made_up_for_by_a_later_part_with_the_same_characters(tmp_path):
    # Rows that differ in their digits only: the Chinese of page 2 and page 3 is the same. The recogniser read the
    # digits of page 2 only; page 3 was read, and a paragraph of its own came back.
    rows2 = ''.join(f'2024年3月{d}日星期五值班张伟' for d in (1, 8, 15, 22, 29))
    rows3 = ''.join(f'2024年4月{d}日星期五值班张伟' for d in (5, 12, 19, 26, 3))
    digits2 = ''.join(f'2024 3 {d} ' for d in (1, 8, 15, 22, 29))
    paragraph = '本月值班人员如有调整须提前三日报告办公室备案并通知相关部门' * 2
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, rows2)], [(PART, rows3), (BELOW, paragraph)])
    table = merged(ON_FIRST + digits2 + rows3, parts=((1, FIRST, ON_FIRST), (2, PART, digits2), (3, PART, rows3)),
                   page_end=3)
    assert tl.lost_text_pages([table, words(3, paragraph)], path) == [2]


@pytest.mark.parametrize('first', [ON_FIRST, ON_FIRST[:8]])
def test_text_the_recogniser_lost_on_the_first_page_of_the_table_is_found(first, tmp_path):
    # The table stands on its first page with the text of all its parts; that text does not make up for a paragraph
    # the first page lost, however long the later part is.
    path = pdf(tmp_path, [(FIRST, first), (BELOW, UNRELATED * 2)], [(PART, ON_PART * 3)])
    table = merged(first + ON_PART * 3, parts=((1, FIRST, first), (2, PART, ON_PART * 3)))
    assert tl.lost_text_pages([table], path) == [1]
    assert tl.lost_text_pages([table, words(1, UNRELATED * 2)], path) == []


@pytest.mark.parametrize('where', ['caption', 'note', None])
def test_a_caption_or_note_the_part_prints_again_is_read_with_it(where, tmp_path):
    # A part that says the table goes on prints the table's caption again, and the recogniser read it there. The
    # table holds it as its caption (or its note), not in its text.
    title = '冷却水系统主要阀门传感器配置一览说明附注规范图示'
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [((30, 40, 540, 60), title), ((30, 70, 540, 160), ON_PART)])
    table = merged(ON_FIRST + ON_PART, parts=((1, FIRST, ON_FIRST), (2, (30, 40, 540, 160), title + ON_PART)))
    if where == 'caption':
        table.caption = title
    elif where == 'note':
        table.metadata['source_footnote'] = title
    assert tl.lost_text_pages([table], path) == ([] if where else [2])


@pytest.mark.parametrize('table', [
    merged(ON_FIRST + ON_PART, page_end=None),                                         # no range
    merged(ON_FIRST + ON_PART, parts=((1, FIRST, ON_FIRST),)),                         # no part on a later page
    merged(ON_FIRST + ON_PART, parts=((2, PART, ON_PART),)),                           # its first part not known
    merged(ON_FIRST + ON_PART, parts=((1, FIRST, ON_FIRST), (2, BELOW, ON_PART))),     # a place where the part is not
    merged(ON_FIRST + ON_PART, parts=((1, FIRST, ON_FIRST), (3, PART, ON_PART))),      # a place beyond the range
    merged(ON_FIRST + ON_PART, kind='text'),                                           # a block that is no table
])
def test_only_the_place_of_a_part_within_the_range_of_its_table_counts(table, tmp_path):
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, ON_PART)], [(PART, ON_PART)])
    assert tl.lost_text_pages([table], path) == [2, 3]


def test_a_part_in_a_font_the_file_embeds_does_not_cover_lost_text_in_one_it_does_not(tmp_path):
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, ON_PART, pymupdf.Font('cjk')), (BELOW, UNRELATED[:24])])
    assert tl.lost_text_pages([merged(ON_FIRST + ON_PART)], path) == [2]


def test_what_stands_in_a_picture_region_counts_for_no_part(tmp_path):
    # The check leaves text inside a picture region aside; the part is not credited with it either.
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, ON_PART), (BELOW, UNRELATED)])
    picture = ParsedBlock('mineru', 'p', 'pdf', 'image', '', 'i', page_idx=2, bbox=place(PART), visual_ref='i.png')
    assert tl.lost_text_pages([merged(ON_FIRST + ON_PART), picture], path) == [2]


def test_a_line_that_only_reaches_into_the_place_of_a_part_is_not_counted_for_it(tmp_path):
    # As for picture regions, a line counts for a place when more than half of it lies inside.
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [((30, 125, 540, 200), ON_PART)])
    with pymupdf.open(path) as doc:
        line = pymupdf.Rect(doc[1].get_text('dict')['blocks'][0]['lines'][0]['bbox'])
    assert 0 < (line & pymupdf.Rect(PART)).get_area() < .5 * line.get_area()
    assert tl.lost_text_pages([merged(ON_FIRST + ON_PART)], path) == [2]


def test_a_part_on_a_page_stored_turned_is_given_nothing(tmp_path):
    # A landscape page stored portrait with /Rotate 90. The place of the part is written in the page as shown and the
    # text layer is read in the page as stored: what stands at the place cannot be told, and the part gives nothing.
    # A note the recogniser lost, at the right edge under the part, repeats words of the table.
    w, h = 842, 595
    shown = lambda rect: [rect[0] / w * 1000, rect[1] / h * 1000, rect[2] / w * 1000, rect[3] / h * 1000]
    first, part, row, side = (30, 40, 812, 300), (30, 40, 812, 200), (30, 40, 812, 60), (650, 220, 800, 560)
    note = '表格项目运行参数' * 5
    for turn, lost in ((90, [2]), (0, [2])):
        doc = pymupdf.open()
        for items in ([(first, ON_FIRST)], [(row, '续表温度压力'), (side, note)]):
            page = doc.new_page(width=h, height=w) if turn else doc.new_page(width=w, height=h)
            page.set_rotation(turn)
            for rect, text in items:
                assert page.insert_textbox(pymupdf.Rect(rect) * page.derotation_matrix, text, fontname='china-s',
                                           fontsize=11, rotate=turn) >= 0
        path = tmp_path / f'turned{turn}.pdf'
        doc.save(path)
        doc.close()
        table = ParsedBlock('mineru', 'p', 'pdf', 'table', ON_FIRST + '续表温度压力', 't', page_idx=1, bbox=shown(first),
                            metadata={'page_end': 2, 'table_part_texts': [
                                {'page': 1, 'bbox': shown(first), 'text': ON_FIRST},
                                {'page': 2, 'bbox': shown(part), 'text': '续表温度压力'}]})
        assert tl.table_parts_by_page(path, [table], {2}, {}) == ({} if turn else {2: (6, 6)})
        assert tl.lost_text_pages([table], path) == lost


def test_a_file_that_cannot_be_read_again_gives_the_part_nothing(tmp_path):
    path = pdf(tmp_path, [(FIRST, ON_FIRST)], [(PART, ON_PART)])
    layer = tl.text_layer_cjk_by_page(path)
    details = tl.page_details(path, [2], {})
    path.unlink()
    assert tl.lost_text_pages([merged(ON_FIRST + ON_PART)], path, layer=layer,
                              detail=lambda pages, boxes: details) == [2]


# ---------------------------------------------------------------- down the PDF route
CJK = {'fontname': 'china-s'}
HEAD = ['名称', '说明']
ROWS1 = [['进水阀门', '控制冷却水进入'], ['出水阀门', '控制冷却水排出']]
ROWS2 = [['压力传感器', '测量管道内压力'], ['温度传感器', '测量管道内温度'], ['流量传感器', '测量管道内流量'],
         ['液位传感器', '测量水箱内液位'], ['安全阀门', '超过压力时打开']]
CUT_TOP, CUT_REST, CUT = ['回水阀门', '控制冷却水'], ['', '返回水箱'], ['回水阀门', '控制冷却水返回水箱']
SHAPES = {
    'rows one after the other': ([[HEAD, *ROWS1], ROWS2], [HEAD, *ROWS1, *ROWS2]),
    'a row cut by the page break': ([[HEAD, *ROWS1, CUT_TOP], [CUT_REST, *ROWS2]], [HEAD, *ROWS1, CUT, *ROWS2]),
}


@pytest.mark.parametrize('shape', SHAPES)
def test_a_table_merged_across_pages_in_fonts_the_file_does_not_embed_is_parsed(shape, tmp_path):
    parts, rows = SHAPES[shape]
    path = printed(tmp_path, *[[(x, y, text, CJK) for x, y, text in cells(part)] for part in parts])
    blocks, chunks, _ = parsed(tmp_path, document(parts, rows), path)
    assert blocks[0].metadata['page_end'] == 2
    assert all(row[0] in chunks[0].text for row in ROWS2) and after_the_label(chunks[0].text) is None


@pytest.mark.parametrize('shape', SHAPES)
def test_a_paragraph_the_recogniser_lost_under_such_a_part_still_stops_the_parse(shape, tmp_path):
    parts, rows = SHAPES[shape]
    lost = [(40, 300 + 20 * i, '现场巡检必须核对操作记录', CJK) for i in range(2)]
    path = printed(tmp_path, *[[(x, y, text, CJK) for x, y, text in cells(part)] + lost * (i == 1)
                               for i, part in enumerate(parts)])
    with pytest.raises(NonRetryableParseError, match='pages 2 '):
        parsed(tmp_path, document(parts, rows), path)


@pytest.mark.parametrize('shape', SHAPES)
def test_a_part_whose_place_also_holds_an_entry_with_content_is_checked_as_any_page(shape, tmp_path):
    # Besides the empty entry, the recogniser gave the part's place an entry that reads the part once more: a block
    # of its own, counted on its page. The part is not counted a second time, and a paragraph the recogniser lost
    # under it (80 characters, more than the part holds) stops the parse as it does on a page without the table.
    parts, rows = SHAPES[shape]
    payload = document(parts, rows)
    payload['content_list'].append({**payload['content_list'][1], 'img_path': 'images/x.jpg', 'table_body': html(parts[1])})
    paragraph = ('现场巡检必须核对操作记录并签字确认后方可离开岗位' * 4)[:80]
    lost = [(40, 300 + 14 * i, paragraph[j:j + 20], CJK) for i, j in enumerate(range(0, 80, 20))]
    pages = [[(x, y, text, CJK) for x, y, text in cells(part)] for part in parts]
    blocks, _, _ = parsed(tmp_path, payload, printed(tmp_path, *pages))
    assert [(block.page_idx, block.metadata.get('page_end')) for block in blocks] == [(1, 2), (2, None)]
    with pytest.raises(NonRetryableParseError, match='pages 2 '):
        parsed(tmp_path, payload, printed(tmp_path, pages[0], pages[1] + lost))


def test_a_header_row_repeated_on_the_next_page_is_parsed(tmp_path):
    # The usual shape: the part prints the header again, and the merge keeps it once.
    head = ['设备名称及规格型号说明', '主要功能及适用范围说明书']
    parts, rows = [[head, *ROWS1], [head, *ROWS2]], [head, *ROWS1, *ROWS2]
    path = printed(tmp_path, *[[(x, y, text, CJK) for x, y, text in cells(part)] for part in parts])
    blocks, chunks, _ = parsed(tmp_path, document(parts, rows), path)
    assert blocks[0].metadata['page_end'] == 2 and all(row[0] in chunks[0].text for row in ROWS2)
    assert 'table_part_texts' not in blocks[0].metadata                       # working data of the check only


@pytest.mark.parametrize('marks', [True, False])
def test_a_part_whose_caption_says_the_table_goes_on_is_parsed(marks, tmp_path):
    # The recogniser merges such a part and empties its caption: no block holds it. What it read there is the part's.
    title = '表3 冷却水系统主要阀门及传感器配置一览表'
    parts, rows = [[HEAD, *ROWS1], ROWS2], [HEAD, *ROWS1, *ROWS2]
    payload = document(parts, rows)
    payload['content_list'][0]['table_caption'] = [title]
    if marks:                                                                 # a row cut by the break: by the marks
        parts, rows = SHAPES['a row cut by the page break']
        payload = document(parts, rows)
        payload['content_list'][0]['table_caption'] = [title]
    box = [30, 38, 270, 200]                                                  # the part's place holds its caption
    page = payload['middle_json']['pdf_info'][1]
    caption = {'type': 'table_caption', 'bbox': [30, 38, 270, 48],
               'lines': [{'spans': [{'type': 'text', 'content': title + '（续）'}]}]}
    for key in ('preproc_blocks', 'para_blocks'):
        page[key][0]['bbox'] = box
    page['preproc_blocks'][0]['blocks'].append(caption)
    page['para_blocks'][0]['blocks'].append({**caption, 'lines': [], 'lines_deleted': True})
    payload['content_list'][1]['bbox'] = [v / (300, 500)[i % 2] * 1000 for i, v in enumerate(box)]
    pages = [[(30, 45, title + '（续）' * i, {**CJK, 'fontsize': 7})] + [(x, y, text, CJK) for x, y, text in cells(part)]
             for i, part in enumerate(parts)]
    blocks, chunks, _ = parsed(tmp_path, payload, printed(tmp_path, *pages))
    assert blocks[0].metadata['page_end'] == 2
