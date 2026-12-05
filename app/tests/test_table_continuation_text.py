"""A table the recogniser merged over several pages stands on its first page; the parts it merged away are left as
empty entries, which make no block. The place of such a part was a source region of the table only when the fold
confirmed its text against the table; when it did not, the entry stayed, made no block, and neither its place nor the
text printed there reached a chunk. Being able to open the page from a citation and being able to read its text back
from a chunk are two different things.

For the parts known from the recogniser's merge marks, the place now always goes with the table, and what the source
prints there is compared with the table as it stands after review: a printed span the table does not have keeps its
printed line, as source text whose cell is not established. These tests follow that down to the chunks and to what
the index gets of them."""
import re
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pymupdf
import pytest

from kb_pipeline.chunking.chunker import blocks_to_chunks
from kb_pipeline.chunking.diagnose import chunk_diagnostics
from kb_pipeline.models import ParsedBlock
from kb_pipeline.parsers import table_repair
from kb_pipeline.parsers.mineru_pdf import mineru_pdf_blocks
from kb_pipeline.parsers.pdf_enhanced import merge_split_tables, parse_pdf_enhanced
from kb_pipeline.parsers.pdf_longpage import restore_page_coordinates
from kb_pipeline.parsers.table_repair import SOURCE_TEXT_LABEL, supplement_table_continuations
from kb_pipeline.pipeline.parse_job import _payload_for_chunk
from kb_search.text import place
from test_marked_table_merges import (ALPHA, BOX, BRAVO, BRAVO_REST, BRAVO_TOP, CHARLIE, DELTA, HEAD, PLACE, cut_row,
                                      document, gone, html, source, table)

TWO_PAGES = [[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE]]            # what the recogniser read, page by page
MERGED = [HEAD, ALPHA, BRAVO, CHARLIE]


def parsed(tmp_path, payload, path, *, answer=None, max_tokens=400):
    """The whole PDF route on a recogniser result: blocks, chunks, and what the index gets of every chunk."""
    with mock.patch('kb_pipeline.parsers.mineru_pdf.call_mineru_sync', return_value=deepcopy(payload)), \
            mock.patch.object(table_repair, 'transcribe_table', return_value=answer or {}):
        blocks = parse_pdf_enhanced(mineru_url='unused', vlm_base_url='http://unused' if answer else '', vlm_api_key='',
                                    vlm_model_id='m' if answer else '', vlm_concurrency=1, path=path, cache_dir=tmp_path)
    chunks = blocks_to_chunks(kb_id='k', file_key=1, content_version='v', parser_profile='p', blocks=blocks,
                              max_tokens=max_tokens, overlap_tokens=0)
    settings = SimpleNamespace(cache_dir=tmp_path, embedding_model_id='m')
    row = {'kb_id': 'k', 'file_key': 1, 'source_path': 'r/source.pdf', 'rel_path': 'source.pdf', 'filename': 'source.pdf',
           'dir': '', 'content_version': 'v', 'size': 1, 'mtime': 1, 'mime_type': 'application/pdf'}
    return blocks, chunks, [_payload_for_chunk(settings, row, chunk, len(chunks)) for chunk in chunks]


def after_the_label(text):
    """The lines kept as source text, or None when the table has none."""
    lines = text.splitlines()
    return lines[lines.index(SOURCE_TEXT_LABEL) + 1:] if SOURCE_TEXT_LABEL in lines else None


def grid(text):
    return [line for line in text.splitlines() if line.startswith('|')]


# ---------------------------------------------------------------- down to the chunk and its sources
def test_a_part_the_table_covers_adds_nothing_and_its_place_is_a_source(tmp_path):
    blocks, chunks, payloads = parsed(tmp_path, cut_row(), source(tmp_path, *TWO_PAGES))
    assert len(blocks) == len(chunks) == 1
    text = chunks[0].text
    assert after_the_label(text) is None                                     # no source text is repeated
    assert [text.count(cell) for cell in ('Alpha', 'after the restart', 'Charlie', 'third reading')] == [1, 1, 1, 1]
    assert [place(payload) for payload in payloads] == ['pages 1–2']
    assert payloads[0]['source_regions'][1] == {'page': 2, 'bbox': PLACE}
    assert not [key for key in blocks[0].metadata if key.startswith('table_continuation')]


def test_a_field_the_table_lacks_is_read_back_from_the_chunk_with_its_page(tmp_path):
    covered = parsed(tmp_path, cut_row(), source(tmp_path, *TWO_PAGES))[1][0].text
    path = source(tmp_path, TWO_PAGES[0], [*TWO_PAGES[1], ['ValveLimit', '']])
    blocks, chunks, payloads = parsed(tmp_path, cut_row(), path)
    assert len(blocks) == len(chunks) == 1                                   # no block of its own, and none is lost
    text = chunks[0].text
    assert after_the_label(text) == ['ValveLimit']                           # the printed line, in no cell
    assert text.split('\n' + SOURCE_TEXT_LABEL)[0] == covered                # the table itself is as it was
    assert blocks[0].metadata['table_continuation_text'] == [{'page': 2, 'bbox': PLACE, 'lines': 1}]
    assert 'table_continuation_regions' not in blocks[0].metadata            # the recogniser's readings have served
    assert [place(payload) for payload in payloads] == ['pages 1–2']
    assert [[region['page'] for region in payload['source_regions']] for payload in payloads] == [[1, 2]]
    assert all(set(region) == {'page', 'bbox'} for payload in payloads for region in payload['source_regions'])


def test_only_the_printed_lines_that_hold_what_is_missing_are_kept(tmp_path):
    path = source(tmp_path, TWO_PAGES[0], [BRAVO_REST, ['Charlie', 'third reading'], ['ValveLimit', '40 kPa'], DELTA])
    payload = document([TWO_PAGES[0], [BRAVO_REST, CHARLIE, DELTA]], [*MERGED, DELTA])
    text = parsed(tmp_path, payload, path)[1][0].text
    assert after_the_label(text) == ['ValveLimit 40 kPa']                    # one line of four, with its short value


@pytest.mark.parametrize('first_page', [[HEAD, ALPHA, BRAVO_TOP], [HEAD, ['Alpha', '7'], BRAVO_TOP]])
def test_a_single_digit_the_recogniser_did_not_read_is_kept(first_page, tmp_path):
    # A digit cannot be looked up in the table as text: with the second first page the table has a 7 in another cell,
    # which says nothing about this one. What decides is the recogniser's own reading of this part.
    payload = document([first_page, TWO_PAGES[1]], [first_page[0], first_page[1], BRAVO, CHARLIE])
    blocks, chunks, payloads = parsed(tmp_path, payload, source(tmp_path, first_page, [*TWO_PAGES[1], ['7', '']]))
    assert after_the_label(chunks[0].text) == ['7']
    assert blocks[0].metadata['table_continuation_text'] == [{'page': 2, 'bbox': PLACE, 'lines': 1}]
    assert [region['page'] for region in payloads[0]['source_regions']] == [1, 2]


def test_of_two_equal_digits_the_one_no_row_was_read_from_is_kept(tmp_path):
    # Read once on this page, printed twice. The line "Charlie 7" is matched with the row of Charlie, which holds its
    # 7; the line that is a 7 and nothing else was read in no row. That line is kept, and the row of Charlie is not
    # repeated; the page stays a source of the table.
    part = [BRAVO_REST, ['Charlie', '7']]
    payload = document([TWO_PAGES[0], part], [HEAD, ALPHA, BRAVO, ['Charlie', '7']])
    blocks, chunks, payloads = parsed(tmp_path, payload, source(tmp_path, TWO_PAGES[0], [*part, ['7', '']]))
    assert after_the_label(chunks[0].text) == ['7']
    assert [place(p) for p in payloads] == ['pages 1–2'] and payloads[0]['source_regions'][1]['page'] == 2


def test_a_single_letter_the_recogniser_did_not_read_is_kept(tmp_path):
    read, printed = [BRAVO_REST, ['Golf', '']], [BRAVO_REST, ['Golf', 'Y']]
    payload = document([TWO_PAGES[0], read], [HEAD, ALPHA, BRAVO, *read[1:]])
    text = parsed(tmp_path, payload, source(tmp_path, TWO_PAGES[0], printed))[1][0].text
    assert after_the_label(text) == ['Golf Y']


@pytest.mark.parametrize('read,kept', [
    (['Golf', '7'], None),
    (['Golf', '7m'], None),                 # read with a sign that is not printed: the 7 is in the reading all the same
    (['Golf', ''], ['Golf ７']),
])
def test_a_wide_digit_is_the_digit_it_stands_for(read, kept, tmp_path):
    payload = document([TWO_PAGES[0], [BRAVO_REST, read]], [HEAD, ALPHA, BRAVO, read])
    path = printed(tmp_path, cells(TWO_PAGES[0]),
                   cells([BRAVO_REST, ['Golf', '']]) + [(140, 100, '７', {'fontname': pymupdf.Font('cjk')})])
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == kept


@pytest.mark.parametrize('read,printed', [
    ([BRAVO_REST, CHARLIE, ['7', '']], [BRAVO_REST, CHARLIE, ['7', '']]),    # read as it is printed
    ([BRAVO_REST, ['75', '']], [BRAVO_REST, ['7', '5']]),                    # two printed cells read as one
    ([BRAVO_REST, ['7', '7']], [BRAVO_REST, ['7', '7']]),                    # the same digit twice, read twice
])
def test_single_characters_the_recogniser_read_add_nothing(read, printed, tmp_path):
    payload = document([TWO_PAGES[0], read], [HEAD, ALPHA, BRAVO, *read[1:]])
    blocks, chunks, _ = parsed(tmp_path, payload, source(tmp_path, TWO_PAGES[0], printed))
    assert after_the_label(chunks[0].text) is None
    assert blocks[0].metadata['page_end'] == 2 and 'table_continuation_text' not in blocks[0].metadata


@pytest.mark.parametrize('dashes', ['——', '––', '‐‐'])
def test_dashes_are_no_content(dashes, tmp_path):
    # Printed in a font that has them (Helvetica as source() uses it prints them as other signs).
    path = printed(tmp_path, cells(TWO_PAGES[0]),
                   cells(TWO_PAGES[1]) + [(140, 120, dashes, {'fontname': pymupdf.Font('cjk')})])
    assert after_the_label(parsed(tmp_path, cut_row(), path)[1][0].text) is None


@pytest.mark.parametrize('read,printed,kept', [
    # "17" read as "1": the page prints one 7 more than was read, but no more 7 standing alone than was read as a
    # cell. The value is found as a span the table lacks; the 7 that was read is not kept as well.
    ([BRAVO_REST, ['7', ''], ['Gauge', '1']], [BRAVO_REST, ['7', ''], ['Gauge', '17']], ['Gauge 17']),
    # "170" read as "10", and of two 7s standing alone one read: the row of Hotel lacks its 7, the row of Golf has
    # its own. The 7 lost in "170" does not make the 7 of Golf look unread.
    ([BRAVO_REST, ['Golf', '7'], ['Hotel', ''], ['Gauge', '10']],
     [BRAVO_REST, ['Golf', '7'], ['Hotel', '7'], ['Gauge', '170']], ['Hotel 7', 'Gauge 170']),
])
def test_a_digit_missing_inside_a_longer_value_keeps_the_line_of_that_value_only(read, printed, kept, tmp_path):
    payload = document([TWO_PAGES[0], read], [HEAD, ALPHA, BRAVO, *read[1:]])
    text = parsed(tmp_path, payload, source(tmp_path, TWO_PAGES[0], printed))[1][0].text
    assert after_the_label(text) == kept


# ---------------------------------------------------------------- what the counts can tell, and what they cannot
TALL = [30, 50, 270, 330]                   # a part's place that also holds what is printed under its rows
NAMES = ['Charlie', 'Delta', 'Echo', 'Foxtrot', 'Golf', 'Hotel', 'India', 'Juliet', 'Kilo', 'Lima']


def tall(payload, page=1, box=TALL):
    """The place of the part on this page reaches down over what is printed under its rows."""
    for key in ('preproc_blocks', 'para_blocks'):
        block = payload['middle_json']['pdf_info'][page][key][0]
        block['bbox'] = block['blocks'][0]['bbox'] = list(box)
    payload['content_list'][page]['bbox'] = [v / (300, 500)[i % 2] * 1000 for i, v in enumerate(box)]
    return payload


def cells(rows, top=80):
    """Rows where source() prints them, as (x, y, text) to be printed with printed()."""
    return [(40 + 100 * c, top + 20 * r, cell) for r, row in enumerate(rows) for c, cell in enumerate(row) if cell]


def printed(tmp_path, *pages):
    """A PDF from (x, y, text) or (x, y, text, insert_text options) per page; a font given as a pymupdf.Font is
    embedded under its own name."""
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page(width=300, height=500)
        for x, y, text, *more in items:
            options = {'fontsize': 8, **(more[0] if more else {})}
            if isinstance(options.get('fontname'), pymupdf.Font):
                font = options['fontname']
                page.insert_font(fontname=font.name.replace(' ', ''), fontbuffer=font.buffer)
                options['fontname'] = font.name.replace(' ', '')
            page.insert_text((x, y), text, **options)
    path = tmp_path / 'source.pdf'
    doc.save(path)
    doc.close()
    return path


def two_fonts(x, y, text, size=8, gap=0):
    """Text as Word and WPS set it: Chinese characters in one font, digits and Latin letters in another, each run
    printed where the one before it ends, or gap points after it (Word's default space between the two kinds)."""
    wide, narrow = pymupdf.Font('cjk'), pymupdf.Font('helv')
    items, run = [], ''
    for char in text + '\0':
        if run and (char == '\0' or (ord(char) > 0x2E7F) != (ord(run[0]) > 0x2E7F)):
            font = wide if ord(run[0]) > 0x2E7F else narrow
            items.append((x, y, run, {'fontname': font, 'fontsize': size}))
            x += font.text_length(run, fontsize=size) + gap
            run = ''
        run += char
    return items


MONTHS = [[f'{m}月报表', f'2024年{i}月'] for i, m in enumerate('一二三四五六七八', 1)]
SLIP = [row if i != 4 else [row[0], row[1].replace('年', '午')] for i, row in enumerate(MONTHS)]
NOTE = '注：数据截至2024年3月。'


@pytest.mark.parametrize('fonts', [two_fonts, lambda x, y, text: [(x, y, text, {'fontname': pymupdf.Font('cjk')})]])
@pytest.mark.parametrize('read,note,kept', [
    (MONTHS, True, None),                                    # everything read, and a note the table has as its note
    (SLIP, False, ['五月报表 2024年5月']),                     # one character read wrongly: that line, and no other
])
def test_a_value_printed_in_two_fonts_is_looked_up_whole(fonts, read, note, kept, tmp_path):
    payload = tall(document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read]))
    if note:
        payload['content_list'][0]['table_footnote'] = [NOTE]
    items = [item for x, y, text in cells([BRAVO_REST, *MONTHS]) for item in fonts(x, y, text)]
    path = printed(tmp_path, cells(TWO_PAGES[0]), items + (fonts(40, 300, NOTE) if note else []))
    text = parsed(tmp_path, payload, path)[1][0].text
    assert after_the_label(text) == kept


def raised(column, rows, mark, top=100):
    """A mark printed raised and smaller right after the value of a column, as its own span on its own baseline (the
    rows as cells([BRAVO_REST, *rows]) prints them)."""
    width = pymupdf.Font('helv').text_length
    return [(40 + 100 * column + width(row[column], fontsize=8), top + 20 * r - 3, mark, {'fontsize': 5})
            for r, row in enumerate(rows) if row[column]]


VALUES = [[name, value] for name, value in zip(NAMES, ['12.5', '13.0', '13.5', '14.0', '14.5', '15.0'])]
UNITS = [[name, 'm'] for name in NAMES[:8]]


@pytest.mark.parametrize('read,extra,footnote', [
    # values with a raised mark, read with their values, and the note of the mark under the part
    ([[n, v + 'a'] for n, v in VALUES], raised(1, VALUES, 'a') + [(40, 240, 'a', {'fontsize': 5}),
                                                                   (45, 242, 'Typical value at 25 degrees.')],
     'a Typical value at 25 degrees.'),
    ([[n, v + 'a'] for n, v in VALUES], raised(1, VALUES, 'a'), None),
    # a unit with a raised 2 in every row, the 2 of one row not read: a raised mark of one character is not judged
    ([[n, 'm2' if i != 5 else 'm'] for i, (n, _) in enumerate(UNITS)], raised(1, UNITS, '2'), None),
    # values with a raised mark the recogniser left out: no row is repeated for its mark
    ([[n, v] for n, v in VALUES], raised(1, VALUES, 'a'), None),
    ([[n, v] for n, v in VALUES], raised(1, VALUES, '1'), None),
    ([[n, 'm2'] for n, _ in UNITS], raised(1, UNITS, '2'), None),
])
def test_raised_marks_keep_nothing(read, extra, footnote, tmp_path):
    rows = VALUES if read[0][1].startswith('12') else UNITS
    payload = tall(document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read]))
    if footnote:
        payload['content_list'][0]['table_footnote'] = [footnote]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST, *rows]) + extra)
    blocks, chunks, payloads = parsed(tmp_path, payload, path)
    assert after_the_label(chunks[0].text) is None
    assert [place(p) for p in payloads] == ['pages 1–2']


FLAGS = [[name, 'Y' if i % 2 == 0 else 'N'] for i, name in enumerate(NAMES)]


@pytest.mark.parametrize('read,shown', [
    ([[n, '✓'] for n in NAMES[:8]], [[n, 'P'] for n in NAMES[:8]]),     # check marks the text layer spells as a letter
    ([r if i != 4 else [r[0], 'V'] for i, r in enumerate(FLAGS)], FLAGS),  # one Y read as V
])
def test_a_character_of_a_column_that_was_read_otherwise_keeps_nothing(read, shown, tmp_path):
    payload = tall(document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read]))
    blocks, chunks, payloads = parsed(tmp_path, payload, source(tmp_path, TWO_PAGES[0], [BRAVO_REST, *shown]))
    assert after_the_label(chunks[0].text) is None                           # no column of rows repeated
    assert [place(p) for p in payloads] == ['pages 1–2']


def test_a_character_of_a_column_one_row_lacks_keeps_that_row_only(tmp_path):
    # One Y of a column of Y and N not read: the line of Golf is matched with the row of Golf, which lacks it. That
    # line is kept, and no other line of the column.
    read = [r if i != 4 else [r[0], ''] for i, r in enumerate(FLAGS)]
    payload = tall(document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read]))
    text = parsed(tmp_path, payload, source(tmp_path, TWO_PAGES[0], [BRAVO_REST, *FLAGS]))[1][0].text
    assert after_the_label(text) == ['Golf Y']


@pytest.mark.parametrize('seven,gap,read,first,kept', [
    ('7', 2, ['7', '5'], ALPHA, None),      # two cells set close together, both read: two values the table has
    ('7', 2, ['7', ''], ALPHA, ['7 5']),    # the second not read: its line
    # the same where another cell of the table holds "75": the text layer gives " 5" touching the 7, "5" a little
    # apart, or "7 " with the space its own
    ('7', 2, ['7', ''], ['Alpha', '75'], ['7 5']),
    ('7', .8, ['7', ''], ['Alpha', '75'], ['7 5']),
    ('7 ', 0, ['7', ''], ['Alpha', '75'], ['7 5']),
    ('7', 0, ['75', ''], ALPHA, None),      # one value whose glyphs touch, read whole
    # glyphs that touch are a sign of one value, not proof of one cell: the second, not read, is found even where
    # another cell of the table holds the two together
    ('7', .4, ['7', ''], ['Alpha', '75'], ['75']),
    ('7', 0, ['7', ''], ['Alpha', '75'], ['75']),
])
def test_values_set_close_together_are_told_apart_by_the_gap_between_them(seven, gap, read, first, kept, tmp_path):
    # The second value is set in another font, so that the text layer gives two spans for the two.
    page = [HEAD, first, BRAVO_TOP]
    payload = document([page, [BRAVO_REST, read]], [HEAD, first, BRAVO, read])
    five = (40 + pymupdf.Font('helv').text_length(seven, fontsize=8) + gap, 100, '5', {'fontname': 'cour'})
    seven = (40, 100, seven)
    path = printed(tmp_path, cells(page), cells([BRAVO_REST]) + [seven, five])
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == kept


def test_a_caption_repeated_on_the_next_page_is_no_cell(tmp_path):
    # The next page prints the caption again, its number in another font: a number of its own that no cell holds.
    payload = document([TWO_PAGES[0], TWO_PAGES[1]], MERGED)
    payload['content_list'][0]['table_caption'] = ['Table 3 Readings']
    caption = [(40, 62, 'Table'), (64, 62, '3', {'fontname': 'hebo'}), (72, 62, 'Readings')]
    path = printed(tmp_path, cells(TWO_PAGES[0]), caption + cells(TWO_PAGES[1]))
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) is None


@pytest.mark.parametrize('mark', ['', '1'])
def test_a_note_the_table_has_is_not_kept_again(mark, tmp_path):
    # The mark of the note, where there is one, is a span of its own on the line of the note: no cell lacks it.
    note = ' '.join(filter(None, [mark, 'Readings in kPa at rest.']))
    payload = tall(cut_row())
    payload['content_list'][0]['table_footnote'] = [note]
    lines = [(40, 240, mark)] * bool(mark) + [(46 if mark else 40, 240, 'Readings in kPa at rest.')]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells(TWO_PAGES[1]) + lines)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) is None
    del payload['content_list'][0]['table_footnote']                         # a note the table does not have is kept
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == [note]


@pytest.mark.parametrize('row,read,kept', [
    ([(40, 100, '7')], ['', ''], ['7']),                                    # a single character and nothing else
    ([(40, 100, 'at rest'), (140, 100, 'Golf'), (170, 100, '7', {'fontname': 'cour'})], ['at rest', 'Golf'],
     ['at rest Golf 7']),                                                   # words of the note, and a cell that is not
])
def test_only_a_line_all_of_whose_words_are_the_note_is_taken_for_the_note(row, read, kept, tmp_path):
    # The table has a note. A row of the part is no line of the note, and its single character counts as any other.
    payload = tall(document([TWO_PAGES[0], [BRAVO_REST, read]], [HEAD, ALPHA, BRAVO, read]))
    payload['content_list'][0]['table_footnote'] = ['Readings in kPa at rest.']
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + row + [(40, 240, 'Readings in kPa at rest.')])
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == kept


ASLANT = {'fontsize': 8, 'morph': (pymupdf.Point(60, 100), pymupdf.Matrix(45))}


@pytest.mark.parametrize('aside,kept', [
    ((260, 100, 'Bravo', {'rotate': 90}), []),                    # a label set upright that the table has
    ((60, 100, 'CONFIDENTIAL', ASLANT), ['CONFIDENTIAL']),        # a stamp set aslant that the table lacks
])
def test_text_that_does_not_run_horizontally_leaves_the_rows_their_lines(aside, kept, tmp_path):
    # Spans that do not run horizontally stand on no printed line, even where they start on the baseline of a row,
    # and are looked up one by one. The rows keep their lines: a single character the recogniser did not read is
    # still kept with its row.
    read = [BRAVO_REST, ['Golf', '']]
    payload = document([TWO_PAGES[0], read], [HEAD, ALPHA, BRAVO, *read[1:]])
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST, ['Golf', '7']]) + [aside])
    with pymupdf.open(path) as doc:                              # the aside text stands in the place, not level
        lines = [line for block in doc[1].get_text('dict')['blocks'] for line in block.get('lines', [])
                 if line['spans'][0]['text'] == aside[2]]
        assert len(lines) == 1 and tuple(lines[0]['dir']) != (1, 0)
        assert pymupdf.Rect(lines[0]['bbox']) in pymupdf.Rect(BOX)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['Golf 7'] + kept


def test_a_table_over_three_pages_keeps_the_lines_of_each_part(tmp_path):
    payload = document([TWO_PAGES[0], TWO_PAGES[1], [DELTA]], [*MERGED, DELTA])
    path = source(tmp_path, TWO_PAGES[0], [*TWO_PAGES[1], ['ValveLimit', '']], [DELTA, ['PumpDelay', '9']])
    blocks, chunks, payloads = parsed(tmp_path, payload, path)
    assert after_the_label(chunks[0].text) == ['ValveLimit', 'PumpDelay 9']  # one label, the parts in page order
    assert blocks[0].metadata['table_continuation_text'] == [{'page': 2, 'bbox': PLACE, 'lines': 1},
                                                             {'page': 3, 'bbox': PLACE, 'lines': 1}]
    assert [place(payload) for payload in payloads] == ['pages 1–3']


def test_a_table_split_into_chunks_carries_the_lines_once(tmp_path):
    path = source(tmp_path, TWO_PAGES[0], [*TWO_PAGES[1], ['ValveLimit', '']])
    _, chunks, payloads = parsed(tmp_path, cut_row(), path, max_tokens=30)
    assert len(chunks) > 1
    assert [after_the_label(chunk.text) for chunk in chunks] == [None] * (len(chunks) - 1) + [['ValveLimit']]
    assert {place(payload) for payload in payloads} == {'pages 1–2'}         # every chunk can open both pages


def notes_of(blocks, chunks):
    return {note['key']: note['params'] for note in chunk_diagnostics(chunks, max_tokens=400, blocks=blocks)['reasons']
            if note['key'].startswith('table_')}


def test_the_console_counts_a_table_with_kept_lines_once(tmp_path):
    path = source(tmp_path, TWO_PAGES[0], [*TWO_PAGES[1], ['ValveLimit', '']])
    blocks, chunks, _ = parsed(tmp_path, cut_row(), path)
    assert 'table_review' not in blocks[0].metadata                           # nothing was asked about this table
    assert notes_of(blocks, chunks) == {'table_source_alignment': [1]}       # and yet its kept lines have no cells
    blocks[0].metadata['table_review'] = {'status': 'unverified', 'model': 'm', 'reason': 'missing_image'}
    assert notes_of(blocks, chunks) == {'table_review_missing_image': [1]}    # counted once, for its review
    blocks[0].metadata['table_review'] = {'status': 'accepted', 'model': 'm'}
    assert notes_of(blocks, chunks) == {'table_source_alignment': [1]}
    covered = parsed(tmp_path, cut_row(), source(tmp_path, *TWO_PAGES))
    assert notes_of(covered[0], covered[1]) == {}                            # nothing kept, nothing to say


def test_every_chunk_of_the_kept_lines_says_that_their_cells_are_not_known(tmp_path):
    lost = [[f'Unread line {i:02d} of the page', ''] for i in range(1, 13)]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([*TWO_PAGES[1], *lost]))
    blocks, chunks, _ = parsed(tmp_path, tall(cut_row(), box=[30, 50, 270, 400]), path, max_tokens=60)
    kept = [after_the_label(chunk.text) for chunk in chunks]
    assert len([lines for lines in kept if lines]) > 1                       # the lines go over more than one chunk
    for chunk, lines in zip(chunks, kept):
        body = [line for line in chunk.text.splitlines() if line.startswith('Unread line')]
        assert (lines or []) == body and chunk.text.count(SOURCE_TEXT_LABEL) == (1 if body else 0)
    assert sum(len(lines or []) for lines in kept) == 12                     # each line once
    assert all(chunk.text.split('\n' + SOURCE_TEXT_LABEL)[0].strip() for chunk in chunks)   # the header still leads


def test_a_part_without_an_entry_in_the_content_list_is_compared_all_the_same(tmp_path):
    payload = cut_row()
    del payload['content_list'][1]
    path = source(tmp_path, TWO_PAGES[0], [*TWO_PAGES[1], ['ValveLimit', '']])
    blocks, chunks, payloads = parsed(tmp_path, payload, path)
    assert after_the_label(chunks[0].text) == ['ValveLimit']
    assert [region['page'] for region in payloads[0]['source_regions']] == [1, 2]


# ---------------------------------------------------------------- where the source says nothing
@pytest.mark.parametrize('case', ['page_without_text', 'page_out_of_the_file'])
def test_a_part_without_readable_text_is_a_source_region_and_adds_nothing(case, tmp_path):
    payload = cut_row()
    payload['content_list'][1]['table_footnote'] = ['Readings in kPa.']
    path = source(tmp_path, TWO_PAGES[0], []) if case == 'page_without_text' else source(tmp_path, TWO_PAGES[0])
    blocks, chunks, payloads = parsed(tmp_path, payload, path)
    assert len(chunks) == 1 and after_the_label(chunks[0].text) is None
    assert 'Readings in kPa.' in chunks[0].text                              # the note of the part is not lost with it
    assert [place(p) for p in payloads] == ['pages 1–2']                     # a scan: its place can still be opened
    assert not [key for key in blocks[0].metadata if key.startswith('table_continuation')]


PARAGRAPH = 'Paragraph after the table.'


def turned(tmp_path, *pages):
    """pages: (turned, (x, y, text) as the page shows). A turned page is stored landscape with /Rotate 90."""
    doc = pymupdf.open()
    for turn, items in pages:
        page = doc.new_page(width=500, height=300) if turn else doc.new_page(width=300, height=500)
        if turn:
            page.set_rotation(90)
        for x, y, text in items:
            page.insert_text(pymupdf.Point(x, y) * page.derotation_matrix, text, fontsize=8, rotate=page.rotation)
    path = tmp_path / 'source.pdf'
    doc.save(path)
    doc.close()
    return path


@pytest.mark.parametrize('turn', [True, False])
def test_a_page_stored_turned_is_not_read_for_its_part(turn, tmp_path):
    # Page 2 prints what the table has, a field it lacks, and a paragraph under the part that the recogniser returns
    # as text of its own. Turned, the part's place would be read in the wrong rectangle: nothing is read there.
    payload = cut_row()
    payload['content_list'].append({'type': 'text', 'text': PARAGRAPH, 'page_idx': 1, 'bbox': [360, 440, 900, 480]})
    for key in ('preproc_blocks', 'para_blocks'):
        payload['middle_json']['pdf_info'][1][key].append(
            {'type': 'text', 'bbox': [110, 220, 270, 240], 'lines': [{'spans': [{'type': 'text', 'content': PARAGRAPH}]}]})
    path = turned(tmp_path, (False, cells(TWO_PAGES[0])),
                  (turn, cells([*TWO_PAGES[1], ['ValveLimit', '']]) + [(110, 232, PARAGRAPH)]))
    blocks, chunks, payloads = parsed(tmp_path, payload, path)
    table = next(chunk for chunk in chunks if chunk.block.block_type == 'table')
    assert after_the_label(table.text) == (None if turn else ['ValveLimit'])
    assert sum(PARAGRAPH in chunk.text for chunk in chunks) == 1                # its own block, and only there
    assert {place(p) for p, c in zip(payloads, chunks) if c is table} == {'pages 1–2'}


def damaged(tmp_path, *pages):
    """pages: (cut, rows). Rows of a page marked cut are printed in an embedded font whose program is cut short; the
    text layer still reads, the font program does not open."""
    doc = pymupdf.open()
    fonts = []
    for cut, rows in pages:
        page = doc.new_page(width=300, height=500)
        if cut:
            fonts.append(page.insert_font(fontname='F0', fontbuffer=pymupdf.Font('tiro').buffer))
        for x, y, text in cells(rows):
            page.insert_text((x, y), text, fontsize=8, **({'fontname': 'F0'} if cut else {}))
    for xref in fonts:                          # the font's program, once the text that uses it is written
        descendant = int(doc.xref_get_key(xref, 'DescendantFonts')[1].strip('[]').split()[0])
        descriptor = int(doc.xref_get_key(descendant, 'FontDescriptor')[1].split()[0])
        program = next(int(value.split()[0]) for key in ('FontFile2', 'FontFile3', 'FontFile')
                       for kind, value in [doc.xref_get_key(descriptor, key)] if kind == 'xref')
        doc.update_stream(program, doc.xref_stream(program)[:700])
    path = tmp_path / 'source.pdf'
    doc.save(path)
    doc.close()
    return path


@pytest.mark.parametrize('pages,payload,kept', [
    # the font of the next page is damaged: that page is compared all the same
    ([(False, TWO_PAGES[0]), (True, [*TWO_PAGES[1], ['ValveLimit', '']])], cut_row(), ['ValveLimit']),
    ([(True, [HEAD, ALPHA, CHARLIE])], document([[HEAD, ALPHA, CHARLIE]], [HEAD, ALPHA, CHARLIE]), None),  # one page
])
def test_a_font_program_that_does_not_open_does_not_stop_the_file(pages, payload, kept, tmp_path):
    blocks, chunks, _ = parsed(tmp_path, payload, damaged(tmp_path, *pages))
    assert len(chunks) == 1 and after_the_label(chunks[0].text) == kept


def waiting(tmp_path, path):
    """The table of cut_row() as it comes to the comparison, before anything is compared."""
    with mock.patch('kb_pipeline.parsers.mineru_pdf.call_mineru_sync', return_value=cut_row()):
        blocks = mineru_pdf_blocks(mineru_url='unused', path=path, cache_dir=tmp_path)
    assert [region['page'] for region in blocks[0].metadata['table_continuation_regions']] == [2]
    return blocks


@pytest.mark.parametrize('case', ['file_does_not_open', 'no_file', 'damaged_lines', 'empty_place', 'region_without_a_place'])
def test_nothing_is_kept_from_a_source_that_cannot_be_read(case, tmp_path):
    good = source(tmp_path, TWO_PAGES[0], [*TWO_PAGES[1], ['ValveLimit', '']])
    blocks = waiting(tmp_path, good)
    before = blocks[0].text
    path = good
    if case == 'file_does_not_open':
        path = tmp_path / 'broken.pdf'
        path.write_bytes(b'not a pdf')
    elif case == 'no_file':
        path = tmp_path / 'missing.pdf'
    elif case == 'empty_place':
        blocks[0].metadata['table_continuation_regions'][0]['bbox'] = [100, 100, 100, 100]
    elif case == 'region_without_a_place':
        blocks[0].metadata['table_continuation_regions'] = [{'page': 2}, {'page': 'x', 'bbox': PLACE}, {'page': 9, 'bbox': PLACE}]
    if case == 'damaged_lines':                                  # a line with broken glyphs cannot supply text
        with mock.patch('kb_pipeline.parsers.pdf_evidence._native_region', return_value=('', [], 3)):
            supplement_table_continuations(blocks, path)
    else:
        supplement_table_continuations(blocks, path)
    assert blocks[0].text == blocks[0].table_markdown == before
    assert not [key for key in blocks[0].metadata if key.startswith('table_continuation')]


def test_a_block_that_is_no_table_any_more_is_left_alone(tmp_path):
    path = source(tmp_path, TWO_PAGES[0], [*TWO_PAGES[1], ['ValveLimit', '']])
    blocks = waiting(tmp_path, path)
    blocks[0].block_type, before = 'image', blocks[0].text
    supplement_table_continuations(blocks, path)
    assert blocks[0].text == before and 'table_continuation_regions' not in blocks[0].metadata
    supplement_table_continuations(blocks, path)                 # and a second pass finds nothing to do


# ---------------------------------------------------------------- with the review, and on a long page
def test_the_lines_join_the_source_text_a_review_left(tmp_path):
    path = source(tmp_path, TWO_PAGES[0], [*TWO_PAGES[1], ['ValveLimit', '']])
    blocks = waiting(tmp_path, path)
    blocks[0].text = blocks[0].table_markdown = blocks[0].text + '\n' + SOURCE_TEXT_LABEL + '\nfirst reading (2)'
    supplement_table_continuations(blocks, path)
    assert blocks[0].text.count(SOURCE_TEXT_LABEL) == 1
    assert after_the_label(blocks[0].text) == ['first reading (2)', 'ValveLimit']


def ruled(tmp_path, *pages):
    """The table with ruled cells, so that its first page has cells of its own to be reviewed against."""
    doc = pymupdf.open()
    for rows in pages:
        page = doc.new_page(width=300, height=500)
        height = (BOX[3] - BOX[1]) / 3
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                x0, x1 = (BOX[0], 110) if c == 0 else (110, BOX[2])
                page.draw_rect(pymupdf.Rect(x0, BOX[1] + r * height, x1, BOX[1] + (r + 1) * height), color=(0, 0, 0), width=0.7)
                if cell:
                    page.insert_text((x0 + 4, BOX[1] + r * height + 14), cell, fontsize=8)
    path = tmp_path / 'ruled.pdf'
    doc.save(path)
    doc.close()
    return path


def test_what_a_review_of_the_first_page_takes_from_a_joined_row_can_still_be_read(tmp_path):
    # The break cuts the last row and nothing else follows. The recogniser lost a cell of page 1, so the table is
    # reviewed against the picture of page 1, which shows the first half of that row only.
    lost = ['Alpha', '']
    payload = document([[HEAD, lost, BRAVO_TOP], [BRAVO_REST]], [HEAD, lost, BRAVO])
    path = ruled(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST])
    answer = {'rows': [list(HEAD), list(ALPHA), list(BRAVO_TOP)]}
    blocks, chunks, payloads = parsed(tmp_path, payload, path, answer=answer)
    text = '\n'.join(chunk.text for chunk in chunks)
    assert 'after the restart' in text                           # in the row, or as a line of source text
    assert [place(p) for p in payloads] == ['pages 1–2']


def test_the_parts_are_compared_with_the_table_as_the_review_leaves_it(tmp_path):
    # The comparison comes after the review, whatever the review did: a value that is no longer in the table and
    # that page 2 prints is kept with its printed line.
    def review(blocks, **_):
        for block in blocks:
            block.text = block.table_markdown = block.text.replace('third reading', '')

    with mock.patch('kb_pipeline.parsers.pdf_enhanced.review_pdf_tables', side_effect=review):
        _, chunks, _ = parsed(tmp_path, cut_row(), source(tmp_path, *TWO_PAGES))
    assert after_the_label(chunks[0].text) == ['Charlie third reading']


def test_the_regions_of_a_long_page_are_put_back_with_the_table():
    block = ParsedBlock(parser='mineru', parser_profile='p', doc_type='pdf', block_type='table', text='| a | b |',
                        table_markdown='| a | b |', block_id='t', page_idx=1, bbox=[0, 0, 1000, 1000],
                        metadata={'page_end': 2, 'table_continuation_regions': [
                            {'page': 2, 'bbox': [100, 0, 900, 500], 'reading': {'characters': {'7': 1}, 'alone': {}}}]})
    tile = dict(page=1, tiled=True, width=600, height=4000)
    restore_page_coordinates([block], [dict(tile, y0=0, y1=2000), dict(tile, y0=2000, y1=4000)])
    assert block.metadata['table_continuation_regions'] == [
        {'page': 1, 'bbox': [100.0, 500.0, 900.0, 750.0], 'reading': {'characters': {'7': 1}, 'alone': {}}}]


# ---------------------------------------------------------------- what is left as it was
def test_a_part_the_row_comparison_found_is_decided_as_before(tmp_path):
    parts, merged = [[HEAD, ALPHA], [HEAD, CHARLIE]], [HEAD, ALPHA, CHARLIE]         # rows one after the other
    covered = parsed(tmp_path, document(parts, merged), source(tmp_path, parts[0], [HEAD, CHARLIE]))
    assert len(covered[1]) == 1 and [place(p) for p in covered[2]] == ['pages 1–2']
    assert not [key for key in covered[0][0].metadata if key.startswith('table_continuation')]
    # text the table lacks: the entry stays as it always did, and nothing is appended for it
    blocks, chunks, payloads = parsed(tmp_path, document(parts, merged), source(tmp_path, parts[0], [HEAD, CHARLIE, ['ValveLimit', '']]))
    assert len(chunks) == 1 and after_the_label(chunks[0].text) is None and 'ValveLimit' not in chunks[0].text
    assert blocks[0].metadata['page_end'] == 2 and 'source_regions' not in blocks[0].metadata
    assert grid(chunks[0].text) == grid(covered[1][0].text)


# ---------------------------------------------------------------- what the place prints, line by line (third review)
def test_a_digit_read_in_one_cell_with_its_unit_is_read(tmp_path):
    # "7" and "kPa" printed in two fonts a few points apart and read as one cell; "170" read as "10" in another row.
    # The 7 lost in "170" does not make the 7 of Golf look unread: only the line of Gauge is kept.
    read = [BRAVO_REST, ['Golf', '7 kPa'], ['Gauge', '10']]
    payload = document([TWO_PAGES[0], read], [HEAD, ALPHA, BRAVO, *read[1:]])
    row = [(40, 100, 'Golf'), (140, 100, '7'), (147, 100, 'kPa', {'fontname': 'cour'}), (40, 120, 'Gauge'),
           (140, 120, '170')]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + row)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['Gauge 170']


@pytest.mark.parametrize('rows,read,kept', [
    # a number and its unit set apart as Word sets Chinese and digits, read in one cell; another row misread
    ([['设备', '5 台'], ['接入', '云平台']], [['设备', '5台'], ['接入', '云平合']], ['接入 云平台']),
    ([['开始', '2024年3月'], ['编号', 'A13']], [['开始', '2024年3月'], ['编号', 'A18']], ['编号 A13']),
    ([['开始', '2024年3月'], ['编号', 'A13']], [['开始', '2024年3月'], ['编号', 'A13']], None),
])
def test_characters_set_apart_are_read_where_the_row_of_their_line_holds_them(rows, read, kept, tmp_path):
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    items = [item for x, y, text in cells([BRAVO_REST, *rows]) for item in two_fonts(x, y, text, gap=2)]
    path = printed(tmp_path, cells(TWO_PAGES[0]), items)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == kept


def test_a_dash_drawn_as_a_line_in_another_row_leaves_a_digit_its_line(tmp_path):
    # The dash of Hotel is a line, not text, and was read as "-": which run it was read from is not known for the
    # line of Hotel only. India lacks its 7 all the same.
    read = [BRAVO_REST, ['Hotel', '-'], ['India', '']]
    payload = document([TWO_PAGES[0], read], [HEAD, ALPHA, BRAVO, *read[1:]])
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST, ['Hotel', ''], ['India', '7']]))
    with pymupdf.open(path) as doc:
        doc[1].draw_line((140, 97), (150, 97))
        doc.save(tmp_path / 'drawn.pdf')
    assert after_the_label(parsed(tmp_path, payload, tmp_path / 'drawn.pdf')[1][0].text) == ['India 7']


@pytest.mark.parametrize('around', [
    [(40, 49.5, 'happy typography gyp')],                    # the line over the place: its descenders reach into it
    [(40, 205, 'Readings in kPa (gauge) at rest')],          # the line under: its capitals reach into it
    [(40, 202.5, 'Paragraph after the table on this page')],   # a paragraph set close under the place
])
def test_the_lines_around_the_place_are_not_read_for_what_reaches_into_it(around, tmp_path):
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells(TWO_PAGES[1]) + around)
    assert after_the_label(parsed(tmp_path, cut_row(), path)[1][0].text) is None


def test_the_caption_of_a_part_is_no_row(tmp_path):
    # The recogniser merges a part with a caption of its own only when the caption says that the table goes on, and
    # empties it: it is no caption of the table. Its place is known, and nothing printed there is kept.
    payload = cut_row()
    payload['content_list'][0]['table_caption'] = ['Table 3 Readings']
    pages = payload['middle_json']['pdf_info']
    caption = {'type': 'table_caption', 'bbox': [30, 52, 270, 66], 'lines': []}
    pages[1]['preproc_blocks'][0]['blocks'].append(caption)
    pages[1]['para_blocks'][0]['blocks'].append({**caption, 'lines_deleted': True})
    printed_caption = [(40, 62, '续表', {'fontname': pymupdf.Font('cjk')}), (60, 62, '3 Readings')]
    path = printed(tmp_path, cells(TWO_PAGES[0]), printed_caption + cells(TWO_PAGES[1]))
    blocks, chunks, _ = parsed(tmp_path, payload, path)
    assert after_the_label(chunks[0].text) is None and blocks[0].metadata['page_end'] == 2
    del pages[1]['preproc_blocks'][0]['blocks'][1]                            # its place not known: its text is kept
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['续表 3 Readings']


def test_text_laid_invisibly_over_a_scan_is_not_what_the_page_prints(tmp_path):
    # OCR software lays its own reading of a scan over the picture in invisible text. The recogniser read the
    # picture; where the two readings differ, the invisible one is no source.
    slips = [BRAVO_REST, ['Char1ie', 'third readlng']]
    path = printed(tmp_path, cells(TWO_PAGES[0]), [(x, y, text, {'render_mode': 3}) for x, y, text in cells(slips)])
    blocks, chunks, payloads = parsed(tmp_path, cut_row(), path)
    assert after_the_label(chunks[0].text) is None
    assert [region['page'] for region in payloads[0]['source_regions']] == [1, 2]


@pytest.mark.parametrize('charlie,kept', [(CHARLIE, None), (['Charlie', ''], ['Charlie third reading'])])
def test_a_row_printed_twice_over_itself_is_read_once(charlie, kept, tmp_path):
    # A bold face imitated by printing the text again three tenths of a point aside. A line kept holds it once.
    payload = document([TWO_PAGES[0], [BRAVO_REST, charlie]], [HEAD, ALPHA, BRAVO, charlie])
    bold = [(x + dx, y, text) for x, y, text in cells(TWO_PAGES[1]) for dx in (0, .3)]
    path = printed(tmp_path, cells(TWO_PAGES[0]), bold)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == kept


@pytest.mark.parametrize('read,shown', [
    ("Operator's guide", 'Operator’s guide'),
    ('"normal" mode', '“normal” mode'),
    ('pass-fail', 'pass–fail'),
    ('pass-fail', 'pass—fail'),
])
def test_quotation_marks_and_dashes_spelled_otherwise_are_read(read, shown, tmp_path):
    payload = document([TWO_PAGES[0], [BRAVO_REST, ['Golf', read]]], [HEAD, ALPHA, BRAVO, ['Golf', read]])
    row = [(40, 100, 'Golf'), (140, 100, shown, {'fontname': pymupdf.Font('cjk')})]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + row)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) is None


def folded(tmp_path, below):
    """The recogniser did not merge page 2 into page 1 but merged page 3 into page 2; merge_split_tables then folds
    the table of page 2 into the table of page 1. Page 3 prints `below` ((x, y, text) items) under its rows, in the
    place of its part. Returns the recogniser's result, the PDF, and that place as the recogniser gives it."""
    low, top = [30, 200, 270, 480], [30, 30, 270, 200]
    th = lambda box: [v / (300, 500)[i % 2] * 1000 for i, v in enumerate(box)]
    first, top_part, rest = [HEAD, DELTA, ['Echo', 'fifth reading 5']], [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE]
    merged = [HEAD, ALPHA, BRAVO, CHARLIE]
    entry = {'type': 'table', 'table_caption': [], 'table_footnote': []}
    payload = {'content_list': [
        {**entry, 'page_idx': 0, 'bbox': th(low), 'img_path': 'images/a.jpg', 'table_body': html(first)},
        {**entry, 'page_idx': 1, 'bbox': th(top), 'img_path': 'images/b.jpg', 'table_body': html(merged)},
        {**entry, 'page_idx': 2, 'bbox': th(top), 'img_path': ''}],
        'middle_json': {'pdf_info': [
            {'page_idx': 0, 'page_size': [300, 500], 'preproc_blocks': [table('a.jpg', first, low)],
             'para_blocks': [table('a.jpg', first, low)]},
            {'page_idx': 1, 'page_size': [300, 500], 'preproc_blocks': [table('b.jpg', top_part, top)],
             'para_blocks': [table('b.jpg', merged, top)]},
            {'page_idx': 2, 'page_size': [300, 500], 'preproc_blocks': [table('c.jpg', rest, top)],
             'para_blocks': [gone(top)]}]}}
    path = printed(tmp_path, cells(first, top=220), cells(top_part, top=50), cells(rest, top=50) + below)
    return payload, path, th(top)


def test_the_console_counts_the_kept_lines_of_a_table_folded_into_the_one_before(tmp_path):
    # The lines kept from page 3 go along with the text of its table, and so does their record: the console counts
    # the table once.
    payload, path, box = folded(tmp_path, cells([['ValveLimit', '']], top=90))
    blocks, chunks, _ = parsed(tmp_path, payload, path)
    assert [(block.page_idx, block.metadata.get('page_end')) for block in blocks] == [(1, 3)]
    assert after_the_label(chunks[0].text) == ['ValveLimit']
    assert blocks[0].metadata['table_continuation_text'] == [{'page': 3, 'bbox': box, 'lines': 1}]
    assert notes_of(blocks, chunks) == {'table_source_alignment': [1]}


def test_a_long_kept_line_split_over_chunks_leaves_room_for_the_label():
    from kb_pipeline.chunking.chunker import split_table_text
    from kb_pipeline.utils import count_tokens
    text = '\n'.join(['| Name | Meaning |', '| --- | --- |', '| Alpha | first reading |', SOURCE_TEXT_LABEL,
                      ' '.join(f'word{i}' for i in range(200))])
    for max_tokens in (60, 120):
        parts = split_table_text(text, max_tokens)
        assert len(parts) > 2 and all(count_tokens(part) <= max_tokens for part in parts)
        assert all(SOURCE_TEXT_LABEL in part.splitlines() for part in parts[1:])


# ---------------------------------------------------------------- source text stays source text (acceptance of v3)
# What follows the label is text of the page whose cells were never established. A bar it prints is the page's own
# character, no cell border: the line is neither a row of the grid when tables are folded together nor cut into
# named cells when the table is chunked.
@pytest.mark.parametrize('line', ['Sensor A 42 kPa', '| Sensor A | 42 kPa |'])
def test_source_text_that_prints_bars_stays_under_the_label_when_the_table_is_folded(line, tmp_path):
    payload, path, box = folded(tmp_path, [(40, 106, 'Calibration pending'), (40, 124, line)])
    blocks, chunks, payloads = parsed(tmp_path, payload, path)
    covered = parsed(tmp_path, *folded(tmp_path, [])[:2])[1][0].text
    text = payloads[0]['text']
    assert len(blocks) == len(chunks) == 1 and blocks[0].metadata['page_end'] == 3
    assert after_the_label(text) == ['Calibration pending', line]
    assert grid(text.split(SOURCE_TEXT_LABEL)[0]) == grid(covered)              # the grid is the table's alone
    assert blocks[0].metadata['table_continuation_text'] == [{'page': 3, 'bbox': box, 'lines': 2}]


def test_the_source_text_of_both_tables_follows_one_label_when_they_are_folded():
    # The first table keeps a line its review left, the second the lines of its later page; both print bars.
    def block(page, box, *lines):
        return ParsedBlock(parser='mineru', parser_profile='p', doc_type='pdf', block_type='table', block_id=f't{page}',
                           page_idx=page, bbox=box, text='\n'.join(lines), table_markdown='\n'.join(lines))
    head = ['| Name | Value |', '| --- | --- |']
    first = block(1, [100, 600, 900, 900], *head, '| Alpha | 12 |', SOURCE_TEXT_LABEL, '| Note | left by the review |')
    second = block(2, [100, 50, 900, 400], *head, '| Bravo | 34 |', SOURCE_TEXT_LABEL, 'Calibration pending',
                   '| Sensor A | 42 kPa |')
    [table] = merge_split_tables([first, second])
    assert table.text.splitlines() == [*head, '| Alpha | 12 |', '| Bravo | 34 |', SOURCE_TEXT_LABEL,
                                       '| Note | left by the review |', 'Calibration pending', '| Sensor A | 42 kPa |']


def chunked(text, budget):
    block = ParsedBlock(parser='pdf', parser_profile='p', doc_type='pdf', block_type='table', block_id='t', page_idx=1,
                        text=text, table_markdown=text)
    return [chunk.text for chunk in blocks_to_chunks(kb_id='k', file_key=1, content_version='v', parser_profile='p',
                                                     blocks=[block], max_tokens=budget, overlap_tokens=0)]


@pytest.mark.parametrize('budget', [128, 400])
@pytest.mark.parametrize('lead', ['Reference | ', 'Reference '])
def test_source_text_is_cut_as_text_and_no_piece_of_it_gets_a_column_name(lead, budget):
    # One line of source text, with a bar or without, from a few words to twice the budget: no piece gets a column
    # name, each chunk that holds a piece says what it is, no chunk is over the budget, and the pieces give the line
    # back.
    from kb_pipeline.utils import count_tokens
    head = ['| Device | Pressure |', '| --- | --- |', '| Pump A | 22 |']
    for n in range(1, 2 * budget):
        line = lead + ' '.join(['inspection'] * n) + ' pending'
        texts = chunked('\n'.join([*head, SOURCE_TEXT_LABEL, line]), budget)
        kept = [after_the_label(text) or [] for text in texts]
        assert not [text for text in texts if 'Device: ' in text or 'Pressure: ' in text]
        assert max(count_tokens(text) for text in texts) <= budget
        assert all(SOURCE_TEXT_LABEL in text.splitlines() for text in texts if 'inspection' in text)
        assert ''.join(''.join(lines) for lines in kept).replace(' ', '') == line.replace(' ', '')
        assert sum('| Pump A | 22 |' in text for text in texts) == 1


def test_a_row_of_the_grid_over_the_budget_is_still_cut_by_its_cells():
    row = '| Pump A | ' + ' '.join(['inspection'] * 300) + ' |'
    texts = chunked('\n'.join(['| Device | Pressure |', '| --- | --- |', row, SOURCE_TEXT_LABEL, '| Sensor A | 42 kPa |']), 128)
    assert len(texts) > 2 and all(text.startswith('Device: Pump A | Pressure: ') for text in texts)
    assert [after_the_label(text) for text in texts if SOURCE_TEXT_LABEL in text] == [['| Sensor A | 42 kPa |']]
    assert not [text for text in texts if 'Device: Sensor' in text or 'Pressure: 42' in text]


# ---------------------------------------------------------------- source text without rows of its own (re-check of v3)
# A continuation page of which the recogniser read nothing but the repeated header, and a table whose body is a
# picture: neither has a row of its own, and what its place prints stands under the label all the same.
def repeated_header(tmp_path, rows, below):
    """Two pages: the table on the first; the second repeats its header, the recogniser reads rows under it, and
    the page prints the lines below under them."""
    low, top = [30, 200, 270, 480], [30, 30, 270, 200]
    th = lambda box: [v / (300, 500)[i % 2] * 1000 for i, v in enumerate(box)]
    content, pages = [], []
    for i, (box, part, name) in enumerate(((low, [HEAD, ALPHA], 'a.jpg'), (top, [HEAD, *rows], 'b.jpg'))):
        content.append({'type': 'table', 'page_idx': i, 'bbox': th(box), 'img_path': f'images/{name}',
                        'table_body': html(part)})
        pages.append({'page_idx': i, 'page_size': [300, 500], 'preproc_blocks': [table(name, part, box)],
                      'para_blocks': [table(name, part, box)]})
    path = printed(tmp_path, cells([HEAD, ALPHA], top=230),
                   cells([HEAD, *rows], top=60) + [(40, 115 + 17 * i, line) for i, line in enumerate(below)])
    return {'content_list': content, 'middle_json': {'pdf_info': pages}}, path


@pytest.mark.parametrize('line', ['Sensor A 42 kPa', '| Sensor A | 42 kPa |'])
@pytest.mark.parametrize('rows', [[], [DELTA]], ids=['header only', 'a row read'])
def test_what_a_continuation_page_prints_and_its_table_lacks_reaches_the_index_with_its_page(rows, line, tmp_path):
    # Read nothing but the repeated header, the page was dropped with its header, and the lines its place prints
    # with it: it stays a block of its own now, on its page, with its review. With a row read it is folded into the
    # table as before, its lines under the label.
    payload, path = repeated_header(tmp_path, rows, ['Calibration pending', line])
    blocks, chunks, payloads = parsed(tmp_path, payload, path)
    [kept] = [p for p in payloads if SOURCE_TEXT_LABEL in p['text']]
    assert after_the_label(kept['text']) == ['Calibration pending', line]
    assert grid(kept['text'].split(SOURCE_TEXT_LABEL)[0])[2:] == (
        ['| Alpha | first reading |', '| Delta | fourth reading |'] if rows else [])  # the grid is the table's alone
    if rows:
        assert len(payloads) == 1 and [r['page'] for r in kept['source_regions']] == [1, 2]
    else:
        assert [p['page_idx'] for p in payloads] == [1, 2] and payloads[1] is kept
        assert grid(payloads[0]['text']) == ['| Name | Meaning |', '| --- | --- |', '| Alpha | first reading |']
        assert kept['table_review']['status'] == 'unverified'


def test_a_continuation_page_that_repeats_only_the_header_adds_nothing(tmp_path):
    payload, path = repeated_header(tmp_path, [], [])
    _, _, payloads = parsed(tmp_path, payload, path)
    assert [(p['page_idx'], grid(p['text'])) for p in payloads] == [
        (1, ['| Name | Meaning |', '| --- | --- |', '| Alpha | first reading |'])]


@pytest.mark.parametrize('lines,stays', [
    ([], False),                                                    # the header alone
    (['FOOTNOTE: Readings at rest.'], False),                       # and the note the table before has as well
    (['FOOTNOTE: Readings at rest. '], False),                      # the same note, a space after it
    ([SOURCE_TEXT_LABEL, 'FOOTNOTE: Readings at rest.'], False),    # the label over a line the table before has
    (['FOOTNOTE: Readings at rest.', 'FOOTNOTE: Page two only.'], True),
    ([SOURCE_TEXT_LABEL, 'Calibration pending'], True),
])
def test_a_continuation_without_rows_stays_only_with_text_the_table_before_lacks(lines, stays):
    def block(page, box, *text):
        return ParsedBlock(parser='mineru', parser_profile='p', doc_type='pdf', block_type='table', block_id=f't{page}',
                           page_idx=page, bbox=box, text='\n'.join(text), table_markdown='\n'.join(text))
    head = ['| Name | Value |', '| --- | --- |']
    first = block(1, [100, 600, 900, 900], *head, '| Alpha | 12 |', 'FOOTNOTE: Readings at rest.')
    second = block(2, [100, 50, 900, 400], *head, *lines)
    out = merge_split_tables([first, second])
    assert out == ([first, second] if stays else [first])
    assert first.text.splitlines() == [*head, '| Alpha | 12 |', 'FOOTNOTE: Readings at rest.']
    assert second.text.splitlines() == [*head, *lines]


@pytest.mark.parametrize('apart', [True, False], ids=['the rows of its page read apart', 'no rows on its page'])
def test_the_table_after_a_continuation_that_stays_is_compared_with_the_table_before_it(apart):
    # A part kept for its text alone is no table to fold the next one into: the next is compared with the table
    # before it, as when the part was dropped. Compared with the part, the rows read apart under it on its page were
    # held apart by the same-page rule, their first row became their header, and the next page went with them.
    def block(bid, page, box, *text):
        return ParsedBlock(parser='mineru', parser_profile='p', doc_type='pdf', block_type='table', block_id=bid,
                           page_idx=page, bbox=box, text='\n'.join(text), table_markdown='\n'.join(text))
    head = ['| Device | Pressure |', '| --- | --- |']
    pump = lambda *n: [f'| Pump {i} | {i * 11} kPa |' for i in n]
    first = block('t1', 1, [100, 600, 900, 900], *head, *pump(1))
    part = block('t2', 2, [100, 40, 900, 80], *head, SOURCE_TEXT_LABEL, '(continued)')
    rows = block('t2 rows', 2, [100, 80, 900, 950], pump(2)[0], '| --- | --- |', *pump(3))
    third = block('t3', 3, [100, 40, 900, 400], pump(4)[0], '| --- | --- |', *pump(5))
    out = merge_split_tables([first, part, rows, third] if apart else [first, part, third])
    assert part.text.splitlines() == [*head, SOURCE_TEXT_LABEL, '(continued)'] and 'page_end' not in part.metadata
    if apart:
        assert out == [first, part] and first.metadata['page_end'] == 3
        assert first.text.splitlines() == [*head, *pump(1, 2, 3, 4, 5)]
    else:
        # two pages from the table before, as when the part was dropped
        assert out == [first, part, third] and first.text.splitlines() == [*head, *pump(1)]
        assert third.text.splitlines() == [pump(4)[0], '| --- | --- |', *pump(5)]


def picture_table(tmp_path, *raw, size=1.4, scan=False):
    """One page whose table the recogniser read as a picture in an empty cell; the page prints the lines raw where
    the table stands, by default small enough for a long line to fit the page. A line given as a list is a row
    printed cell by cell, the cells far apart; with scan, every word of it is an object of its own in an invisible
    text layer, as the recognised text of a scanned page. A line given as (x, y, text[, insert_text options]) is
    printed where it says."""
    body = "<table><tr><td><img src='fixture.png'/></td></tr></table>"
    layout = table('a.jpg', [['']], [40, 60, 1530, 380])
    layout['blocks'][0]['lines'][0]['spans'][0]['html'] = body
    payload = {'content_list': [{'type': 'table', 'page_idx': 0, 'bbox': [25, 37.5, 956.25, 237.5],
                                 'img_path': 'images/a.jpg', 'table_body': body}],
               'middle_json': {'pdf_info': [{'page_idx': 0, 'page_size': [1600, 1600], 'preproc_blocks': [layout],
                                             'para_blocks': [layout]}]}}
    doc = pymupdf.open()
    page = doc.new_page(width=1600, height=1600)
    for i, line in enumerate(raw):
        if isinstance(line, tuple):
            x, y, text, *more = line
            page.insert_text((x, y), text, **{'fontsize': size, **(more[0] if more else {})})
            continue
        if isinstance(line, str):
            page.insert_text((50, 130 + 20 * i), line, fontsize=size)
            continue
        for x, cell in zip((50, 400, 700), line):
            for word in (cell.split() if scan else [cell]):
                page.insert_text((x, 130 + 20 * i), word, fontsize=size, render_mode=3 if scan else 0)
                x += pymupdf.get_text_length(word + ' ', fontsize=size)
    path = tmp_path / 'source.pdf'
    doc.save(path)
    doc.close()
    return payload, path


def nonblank(text):
    return ''.join(text.split())


@pytest.mark.parametrize('words', [2, 180])
@pytest.mark.parametrize('bars', [False, True])
def test_a_table_whose_body_is_a_picture_is_read_as_a_picture_whatever_its_source_text_prints(bars, words, tmp_path):
    # A kept line printed with bars passed for a grid: the table was kept from the visual reader, and a long line was
    # cut by cell under column names. Bars or not, the picture is read now, and the line is cut as text.
    from kb_pipeline.utils import count_tokens
    raw = ('| Sensor A | ' if bars else 'Sensor A ') + ' '.join(['inspection'] * words) + ' pending' + (' |' if bars else '')
    payload, path = picture_table(tmp_path, raw)
    with mock.patch('kb_pipeline.parsers.pdf_enhanced.enrich_blocks_with_vlm', side_effect=lambda b, **kw: b) as visual:
        blocks, chunks, payloads = parsed(tmp_path, payload, path, max_tokens=128)
    texts = [p['text'] for p in payloads]
    assert [b.block_type for b in blocks] == ['image'] and len(visual.call_args.args[0]) == 1
    assert not [text for text in texts if '列1:' in text or '列2:' in text]
    assert all(SOURCE_TEXT_LABEL in text.splitlines() for text in texts if 'inspection' in text)
    assert nonblank(''.join(''.join(after_the_label(text) or []) for text in texts)) == nonblank(raw)
    assert max(count_tokens(text) for text in texts) <= 128


@pytest.mark.parametrize('fallback', [False, True], ids=['body from the recogniser', 'body from the table text'])
def test_a_grid_of_its_own_keeps_a_table_a_table_and_a_picture_alone_does_not(fallback, tmp_path):
    from PIL import Image
    crop = tmp_path / 'crop.png'
    Image.new('RGB', (40, 20), 'white').save(crop)
    picture = "<table><tr><td><img src='crop.png'/></td></tr></table>"
    kept = [SOURCE_TEXT_LABEL, '| Sensor A | 42 kPa |', 'Calibration pending']

    def block(own, body):
        text = '\n'.join([*own, *kept])
        return ParsedBlock(parser='mineru', parser_profile='p', doc_type='pdf', block_type='table', block_id='t',
                           page_idx=1, text=text, table_markdown=text,
                           metadata={'table_review': {'status': 'partial', 'reason': 'rows_unverified'},
                                     'table_review_image': str(crop),
                                     'source_item': {} if fallback else {'table_body': body}})
    grid_of_its_own = block(['| Device | Pressure |', '| --- | --- |', '| Pump A | 22 |'],
                            html([['Device', 'Pressure'], ['Pump A', '22']]))
    picture_alone = block([picture], picture)
    table_repair.route_image_only_tables([grid_of_its_own, picture_alone])
    assert grid_of_its_own.block_type == 'table' and grid_of_its_own.metadata['table_review']['status'] == 'partial'
    assert picture_alone.block_type == 'image' and picture_alone.text.splitlines() == kept


NATIVE = '| Sensor A | 42 kPa | \n\n  Calibration pending'     # the text of the place, spaces as the text layer gives them
# Rows of cells set apart: the text layer pads the gap between two cells with spaces (or, where it could not read
# every glyph of the place, joins the pieces of a line with none), the review joins them by one space.
APART = 'Sensor A       42 kPa\n\nSensor B       17 kPa\n\nCalibration pending'
GLUED = 'Sensor A42 kPa\nSensor B17 kPa\nCalibration pending'
AS_KEPT = ['Sensor A 42 kPa', 'Sensor B 17 kPa', 'Calibration pending']


@pytest.mark.parametrize('native,kept,lines', [
    # two lines of the text kept by the review (stripped, in an order of their own) and a line of another page
    (NATIVE, ['Calibration pending', '| Sensor A | 42 kPa |', 'Page 2: Sensor B 17 kPa'],
     [SOURCE_TEXT_LABEL, *NATIVE.splitlines(), 'Page 2: Sensor B 17 kPa']),
    # a line of it kept, and kept again for another page that prints it as well: that copy stays
    (NATIVE, ['Calibration pending', 'Page 2: Sensor B 17 kPa', 'Calibration pending'],
     [SOURCE_TEXT_LABEL, *NATIVE.splitlines(), 'Page 2: Sensor B 17 kPa', 'Calibration pending']),
    # the text kept whole: nothing to add, as before
    (NATIVE, NATIVE.splitlines(), [SOURCE_TEXT_LABEL, *NATIVE.splitlines()]),
    # no label: the text follows the picture, as before
    (NATIVE, None, NATIVE.splitlines()),
    # the same lines but for their spaces
    (APART, AS_KEPT, [SOURCE_TEXT_LABEL, *APART.splitlines()]),
    (GLUED, AS_KEPT, [SOURCE_TEXT_LABEL, *GLUED.splitlines()]),
    # ... and one of them kept again for another page: that copy stays, as it was kept
    (APART, [*AS_KEPT, 'Sensor B 17 kPa'], [SOURCE_TEXT_LABEL, *APART.splitlines(), 'Sensor B 17 kPa']),
], ids=['lines of it kept', 'a line another page prints again', 'kept whole', 'nothing kept',
        'cells set apart', 'cells read without a space', 'a row of cells set apart another page prints again'])
def test_a_table_read_as_a_picture_holds_each_line_of_its_source_text_once(native, kept, lines, tmp_path):
    # Routed to the visual reader, the table got the text of its place whole after the lines the review had kept of
    # it: the lines they share were there twice. The text follows the label once now, whole; what it lacks after it.
    from PIL import Image
    crop = tmp_path / 'crop.png'
    Image.new('RGB', (40, 20), 'white').save(crop)
    picture = "<table><tr><td><img src='crop.png'/></td></tr></table>"
    text = '\n'.join([picture] + ([SOURCE_TEXT_LABEL, *kept] if kept else []))
    block = ParsedBlock(parser='mineru', parser_profile='p', doc_type='pdf', block_type='table', block_id='t',
                        page_idx=1, text=text, table_markdown=text,
                        metadata={'table_review': {'status': 'unverified'}, 'table_review_image': str(crop),
                                  'source_item': {'table_body': picture}, 'table_source_text': native})
    table_repair.route_image_only_tables([block])
    assert block.block_type == 'image' and block.text.splitlines() == lines
    assert block.metadata['visual_source_context'] == native


@pytest.mark.parametrize('read', [False, True], ids=['picture not read', 'picture read'])
@pytest.mark.parametrize('bars', [False, True])
def test_the_source_text_of_a_table_read_as_a_picture_is_in_its_chunk_once(bars, read, tmp_path):
    # The text was there twice, and the reading of the picture kept both: it found the text whole in the block.
    lines = (['| Sensor A | 42 kPa |', '| Sensor B | 17 kPa |'] if bars else ['Sensor A 42 kPa', 'Sensor B 17 kPa']) + [
        'Calibration pending']
    payload, path = picture_table(tmp_path, *lines, size=8)
    answer = lambda jobs, **kw: {job[0]: {'summary': 'A table of two sensor readings.', 'kind': 'table',
                                          'facts': ['Sensor A reads 42 kPa.'], 'confidence': 'high'} for job in jobs}
    with (mock.patch('kb_pipeline.parsers.visual_blocks.caption_images_parallel', side_effect=answer) if read else
          mock.patch('kb_pipeline.parsers.pdf_enhanced.enrich_blocks_with_vlm', side_effect=lambda b, **kw: b)):
        blocks, chunks, payloads = parsed(tmp_path, payload, path, max_tokens=128)
    [text] = [p['text'] for p in payloads]
    assert [b.block_type for b in blocks] == ['image'] and ('VISUAL SUMMARY:' in text) == read
    assert [text.splitlines().count(line) for line in lines] == [1, 1, 1]
    assert set(lines) <= set(after_the_label(text))


@pytest.mark.parametrize('read', [False, True], ids=['picture not read', 'picture read'])
@pytest.mark.parametrize('scan', [False, True], ids=['a text object per cell', 'a scan, an object per word'])
def test_a_row_of_cells_set_apart_is_in_the_chunk_of_a_table_read_as_a_picture_once(scan, read, tmp_path):
    # The text of the place pads the gap between two cells with spaces, the review kept the row with one: compared
    # as spelled, every row of more than one cell was there twice, and stayed twice once the picture was read.
    rows = [['Sensor A', '42 kPa', 'ok'], ['Sensor B', '17 kPa', 'low'], ['Calibration pending']]
    payload, path = picture_table(tmp_path, *rows, size=8, scan=scan)
    answer = lambda jobs, **kw: {job[0]: {'summary': 'A table of two sensor readings.', 'kind': 'table',
                                          'facts': ['Sensor A reads 42 kPa.'], 'confidence': 'high'} for job in jobs}
    with (mock.patch('kb_pipeline.parsers.visual_blocks.caption_images_parallel', side_effect=answer) if read else
          mock.patch('kb_pipeline.parsers.pdf_enhanced.enrich_blocks_with_vlm', side_effect=lambda b, **kw: b)):
        blocks, chunks, payloads = parsed(tmp_path, payload, path, max_tokens=256)
    texts = [p['text'] for p in payloads]
    lines = [nonblank(line) for text in texts for line in text.splitlines()]
    after = {nonblank(line) for text in texts for line in after_the_label(text) or []}
    assert [b.block_type for b in blocks] == ['image'] and any('VISUAL SUMMARY:' in t for t in texts) == read
    assert [lines.count(nonblank(' '.join(row))) for row in rows] == [1, 1, 1]
    assert {nonblank(' '.join(row)) for row in rows} <= after


def scanned(rows, jitter, size=8):
    """The rows of a scan's invisible text layer, as lines for picture_table: a word per object, and each cell on a
    baseline of its own, fitted to its own pixels (the first cell of a row a little higher, the third lower)."""
    items = []
    for r, row in enumerate(rows):
        for c, (x, cell) in enumerate(zip((50, 400, 700), row)):
            for word in cell.split():
                items.append((x, 130 + 20 * r + (c - 1) * jitter, word, {'render_mode': 3, 'fontsize': size}))
                x += pymupdf.get_text_length(word + ' ', fontsize=size)
    return items


SMALL = {'fontsize': 5}
SHAPES = {
    'a raised mark beside a value': ([(50, 130, 'Sensor A'), (400, 130, '42 kPa'), (425, 127, '1', SMALL),
                                      (50, 150, 'Sensor B'), (400, 150, '17 kPa')], ['Sensor A', '42 kPa', 'Sensor B']),
    'a raised mark of two characters': ([(50, 130, 'Total'), (68, 127, 'ab', SMALL), (400, 130, '59 kPa')],
                                        ['Total', '59 kPa']),
    'a subscript': ([(50, 130, 'CO'), (62, 132, '2', SMALL), (66, 130, ' level'), (400, 130, '410 ppm')],
                    ['level', '410 ppm']),
    'cells a point apart': ([(50, 130, 'Sensor A'), (400, 131, '42 kPa'), (50, 150, 'Sensor B'), (400, 150, '17 kPa')],
                            ['Sensor A', '42 kPa', 'Sensor B', '17 kPa']),
    'cells of two sizes': ([(50, 130, 'Sensor A', {'fontsize': 10}), (400, 132, '42 kPa')], ['Sensor A', '42 kPa']),
    'a scan, each cell on a baseline of its own': (scanned([['Pump A', '42 kPa', 'low'], ['Pump B', '17 kPa', 'high']],
                                                           0.24), ['Pump A', '42 kPa', 'Pump B', '17 kPa', 'high']),
}


@pytest.mark.parametrize('read', [False, True], ids=['picture not read', 'picture read'])
@pytest.mark.parametrize('shape', SHAPES)
def test_the_text_of_the_place_of_a_table_read_as_a_picture_is_in_its_chunk_once_whatever_its_lines(shape, read,
                                                                                                    tmp_path):
    # The review picked the lines of the text of the place one by one, and spelled and cut them otherwise: a raised
    # mark, a subscript or a cell a little lower took a line apart or out, the pieces of a line were joined by one
    # space. However compared, such lines were not the lines of the text the visual reader was given whole, and the
    # rows were there twice. The review keeps the text whole now, as its place prints it.
    items, words = SHAPES[shape]
    payload, path = picture_table(tmp_path, *items, size=8)
    answer = lambda jobs, **kw: {job[0]: {'summary': 'A table of readings.', 'kind': 'table', 'confidence': 'high'}
                                 for job in jobs}
    with (mock.patch('kb_pipeline.parsers.visual_blocks.caption_images_parallel', side_effect=answer) if read else
          mock.patch('kb_pipeline.parsers.pdf_enhanced.enrich_blocks_with_vlm', side_effect=lambda b, **kw: b)):
        blocks, chunks, payloads = parsed(tmp_path, payload, path, max_tokens=2000)
    flat = nonblank('\n'.join(p['text'] for p in payloads))
    assert [b.block_type for b in blocks] == ['image'] and ('VISUALSUMMARY:' in flat) == read
    assert [flat.count(nonblank(word)) for word in words] == [1] * len(words)
    assert flat.count(nonblank(blocks[0].metadata['visual_source_context'])) == 1


@pytest.mark.parametrize('shape', ['a raised mark beside a value', 'cells a point apart'])
def test_a_table_read_as_a_picture_keeps_the_text_of_its_place_as_printed_and_without_its_picture_stays_a_table(
        shape, tmp_path):
    # What the review leaves, before the table is routed: the text of its place after the label, whole and as
    # printed. Without its picture the table is not routed, and stays as the review left it.
    payload, path = picture_table(tmp_path, *SHAPES[shape][0], size=8)
    with mock.patch('kb_pipeline.parsers.pdf_enhanced.route_image_only_tables'), \
            mock.patch('kb_pipeline.parsers.pdf_enhanced.enrich_blocks_with_vlm', side_effect=lambda b, **kw: b):
        blocks, chunks, payloads = parsed(tmp_path, payload, path, max_tokens=2000)
    [block] = blocks
    native = block.metadata['table_source_text']
    assert block.block_type == 'table' and after_the_label(block.text) == native.splitlines()
    text = block.text
    Path(block.metadata['table_review_image']).unlink()
    table_repair.route_image_only_tables([block])
    assert block.block_type == 'table' and block.text == text


def test_a_table_read_as_a_picture_whose_place_prints_nothing_it_lacks_keeps_only_its_legend(tmp_path):
    # The text of its place is kept whole where the comparison found some of it missing, not for a legend alone.
    picture = "<table><tr><td><img src='crop.png'/></td></tr></table>"
    block = ParsedBlock(parser='mineru', parser_profile='p', doc_type='pdf', block_type='table', block_id='t',
                        page_idx=1, text=picture, table_markdown=picture, caption='Table 3 Sensor readings',
                        metadata={'table_review_reasons': ['symbol_legend'], 'table_missing_spans': [],
                                  'table_source_text': 'Table 3 Sensor readings',
                                  'table_source_legend': 'Legend: * calibrated', 'source_item': {'table_body': picture}})
    table_repair.review_pdf_tables([block], base_url='', api_key='', model_id='', cache_dir=tmp_path)
    assert after_the_label(block.text) == ['Legend: * calibrated']


def pictures_over_two_pages(tmp_path, first, second, raised=False, caption=None, names=('p0.jpg', 'p1.jpg')):
    """A table over two pages that the recogniser read as a picture on each and merged (its marks). Page by page, the
    rows the page prints where the table stands, a name and a value set apart. With raised, page 1 sets a mark of one
    character raised and smaller right after the value of its second row: "42" and a raised "1", "421" in the text
    layer. With caption, the recogniser gives the table that caption. names: the files of the two pictures."""
    parts = [[[f"<img src='{name}'/>"]] for name in names]
    payload = document(parts, [row for part in parts for row in part])
    if caption:
        payload['content_list'][0]['table_caption'] = [caption]
    path = tmp_path / 'source.pdf'
    with pymupdf.open() as pdf:
        for i, rows in enumerate((first, second)):
            page = pdf.new_page(width=300, height=500)
            for n, row in enumerate(rows):
                for x, word in zip((40, 140), row):
                    page.insert_text((x, 80 + 20 * n), word, fontsize=8)
            if i == 0 and raised:
                page.insert_text((140 + pymupdf.get_text_length(first[1][1], fontsize=8), 97), '1', fontsize=5)
        pdf.save(path)
    return payload, path


def indexed(tmp_path, payload, path):
    """Blocks, what the index gets of every chunk, and all of its text on one line; the review gets no answer, the
    picture is read."""
    answer = lambda jobs, **kw: {job[0]: {'summary': 'Equipment readings.', 'kind': 'table', 'confidence': 'high'}
                                 for job in jobs}
    with mock.patch('kb_pipeline.parsers.visual_blocks.caption_images_parallel', side_effect=answer):
        blocks, chunks, payloads = parsed(tmp_path, payload, path, answer={'error': 'fixture'}, max_tokens=400)
    return blocks, payloads, ' '.join(' '.join(p['text'].split()) for p in payloads)


def times(line, text):
    """How often line stands in text as a whole (no longer value or name around it)."""
    return len(re.findall(r'(?<!\S)' + re.escape(line) + r'(?!\S)', text))


PAGE_1 = [('Station', 'Value'), ('Pump A', '42'), ('Pump B', '91')]


@pytest.mark.parametrize('raised,second,counts', [
    # page 1 reads "Pump A 421" in its text layer (a raised "1" after "42"), page 2 prints "Pump B 421"
    (True, [('Pump B', '421'), ('End', '70')], {'Pump B 421': 1, 'End 70': 1}),
    # every word of page 2's "Pump B 42" stands on page 1, in two other rows
    (False, [('Pump B', '42'), ('End', '70')], {'Pump B 42': 1, 'End 70': 1}),
    (True, [('Pump B', '42'), ('End', '70')], {'Pump B 42': 1, 'End 70': 1}),
    # as before: a value no line of page 1 holds; a line page 2 does not print
    (False, [('Pump B', '421'), ('End', '70')], {'Pump B 421': 1, 'End 70': 1}),
    (True, [('Pump B', '42.1'), ('End', '70')], {'Pump B 42.1': 1, 'End 70': 1}),
    (True, [('End', '70')], {'Pump B 421': 0, 'Pump B 42': 0, 'End 70': 1}),
    # a row page 1 prints as well is what page 2 prints all the same
    (False, [('Pump B', '91'), ('End', '70')], {'Pump B 91': 2, 'End 70': 1}),
], ids=['a raised mark read into a value', 'its words in other rows', 'both', 'a value of its own', 'a decimal value',
        'not printed', 'printed on both pages'])
def test_what_another_page_prints_is_kept_for_a_table_read_as_a_picture_whatever_the_first_page_prints(
        raised, second, counts, tmp_path):
    # A table whose body is a picture holds no text of its own; the text of its first page's place follows its label,
    # whole. Looked up in that text word by word, a line of page 2 was had when its words stood there in other lines,
    # and the reading of page 2 was lost: "Pump B 421" (page 1 prints "Pump A 42" with a raised "1", read "421", and
    # "Pump B 91"), "Pump B 42". Page 2 is compared with the table's own text, which is none, and its caption and notes.
    payload, path = pictures_over_two_pages(tmp_path, PAGE_1, second, raised=raised)
    blocks, payloads, flat = indexed(tmp_path, payload, path)
    assert [b.block_type for b in blocks] == ['image'] and [place(p) for p in payloads] == ['pages 1–2']
    assert {line: times(line, flat) for line in counts} == counts
    assert times('Pump B 91', flat) == counts.get('Pump B 91', 1) and times('Station Value', flat) == 1


def test_a_continuation_page_that_prints_the_caption_again_adds_no_caption_to_a_table_read_as_a_picture(tmp_path):
    # Compared with its caption and notes still: a continuation page that prints the caption of the table again
    # adds what it prints besides.
    payload, path = pictures_over_two_pages(tmp_path, PAGE_1, [('Table 3 Readings',), ('Pump B', '42')],
                                            caption='Table 3 Readings')
    blocks, payloads, flat = indexed(tmp_path, payload, path)
    assert [b.block_type for b in blocks] == ['image'] and blocks[0].caption == 'Table 3 Readings'
    assert times('Pump B 42', flat) == 1 and flat.count('Table 3 Readings') == 1
    assert [region['lines'] for region in blocks[0].metadata['table_continuation_text']] == [1]


def test_a_row_of_short_numbers_another_page_prints_is_kept_though_they_stand_in_the_names_of_the_pictures(tmp_path):
    # The recogniser names the pictures it writes by a hash of digits and letters ("images/<64 hex>.jpg"). Looked up
    # in the markup of the table, a row of short numbers that page 2 prints was had when each number stood in one of
    # those names, and it was lost. The names are no text of the table.
    names = ['images/9c1e42b7' + 'e' * 56 + '.jpg', 'images/a85f0d3c' + 'f' * 56 + '.jpg']
    payload, path = pictures_over_two_pages(tmp_path, PAGE_1, [('42', '85'), ('End', '70')], names=names)
    blocks, payloads, flat = indexed(tmp_path, payload, path)
    assert [b.block_type for b in blocks] == ['image'] and [place(p) for p in payloads] == ['pages 1–2']
    assert times('42 85', flat) == 1 and times('End 70', flat) == 1 and times('Pump B 91', flat) == 1


CHANNELS = ' '.join(f'CH-{i:03d}' for i in range(88))
OUTLET = 'Outlet pressure 9074 kPa'


def wide_picture_table(tmp_path, height, repeated):
    """A table read as a picture on two pages 2,440 pt wide, merged by the recogniser's marks. Page 1 prints one row of
    88 channel names in a place height pt high; page 2 prints that row again (repeated) and a reading of its own."""
    parts = [[[f"<img src='p{i}.png'/>"]] for i in range(2)]
    merged = [row for part in parts for row in part]
    items, pages = [], []
    path = tmp_path / 'source.pdf'
    with pymupdf.open() as pdf:
        for i, (box, lines) in enumerate((([20, 50, 2420, 50 + height], [CHANNELS]),
                                          ([20, 50, 2420, 140], [CHANNELS, OUTLET] if repeated else [OUTLET]))):
            page = pdf.new_page(width=2440, height=500)
            for n, line in enumerate(lines):
                page.insert_text((26, 61 + 20 * n), line, fontsize=6)
            items.append({'type': 'table', 'page_idx': i, 'img_path': '' if i else 'images/p0.png',
                          'bbox': [1000 * v / (2440, 500)[n % 2] for n, v in enumerate(box)],
                          **({} if i else {'table_body': html(merged)})})
            pages.append({'page_idx': i, 'page_size': [2440, 500], 'preproc_blocks': [table(f'p{i}.png', parts[i], box)],
                          'para_blocks': [gone(box) if i else table('p0.png', merged, box)]})
        pdf.save(path)
    return {'content_list': items, 'middle_json': {'pdf_info': pages}}, path


@pytest.mark.parametrize('budget', [300, 400])
@pytest.mark.parametrize('height,repeated,described', [
    (20, True, False),          # its picture 119 times wider than high: not described; page 2 prints the row again
    (20, False, False),
    (80, True, True),           # 30 times wider than high: described
], ids=['not described, row printed again', 'not described', 'described'])
def test_what_a_later_page_prints_is_indexed_when_the_picture_of_the_table_is_not_described(
        height, repeated, described, budget, tmp_path):
    # Codex's case (folder 21): a picture the model is not given (vision.filter.degenerate_image) kept no more of its
    # text than the budget, the lines of page 2 last. The row page 2 prints again took the budget, and the reading
    # under it was not indexed. Its text is what the pages print: the chunker cuts it, at the budget of the library.
    payload, path = wide_picture_table(tmp_path, height, repeated)
    answer = lambda jobs, **kw: {job[0]: {'summary': 'Measurements.'} for job in jobs}
    with mock.patch('kb_pipeline.parsers.mineru_pdf.call_mineru_sync', return_value=deepcopy(payload)), \
            mock.patch.object(table_repair, 'transcribe_table', return_value={}), \
            mock.patch('kb_pipeline.parsers.visual_blocks.caption_images_parallel', side_effect=answer):
        blocks = parse_pdf_enhanced(mineru_url='unused', vlm_base_url='unused', vlm_api_key='', vlm_model_id='m',
                                    vlm_concurrency=1, path=path, cache_dir=tmp_path, merge_target_tokens=2 * budget)
    chunks = blocks_to_chunks(kb_id='k', file_key=1, content_version='v', parser_profile='p', blocks=blocks,
                              max_tokens=budget, overlap_tokens=0)
    flat = ' '.join(' '.join(chunk.text.split()) for chunk in chunks)
    assert [b.block_type for b in blocks] == ['image'] and blocks[0].metadata['image_only_table']
    assert blocks[0].metadata.get('vlm_skip_reason') == (None if described else 'degenerate_aspect')
    assert times(OUTLET, flat) == 1 and flat.count('CH-087') == (2 if repeated else 1)


def test_a_table_with_rows_of_its_own_keeps_a_line_both_pages_print_and_it_lacks_once(tmp_path):
    # A table with rows of its own is compared as before, with all it holds after review: the line its first page
    # prints and its rows lack follows its label, and the same line printed again on page 2 is not kept again.
    path = source(tmp_path, [*TWO_PAGES[0], ['ValveLimit']], [*TWO_PAGES[1], ['ValveLimit']])
    blocks, chunks, payloads = parsed(tmp_path, cut_row(), path)
    assert [b.block_type for b in blocks] == ['table'] and len(chunks) == 1
    assert after_the_label(chunks[0].text) == ['ValveLimit']
    assert [place(p) for p in payloads] == ['pages 1–2']


@pytest.mark.parametrize('budget', [128, 400])
@pytest.mark.parametrize('bars', [True, False])
def test_the_source_text_of_a_table_without_rows_is_cut_as_text(bars, budget):
    # A table whose body is a picture that cannot be read stays a table. The first line of its source text that
    # prints bars was its first row: the label went into the header, and the line was cut by cell under column names.
    # Bars or not, it is cut as a table without rows always was: its own line once, at the start, not in every chunk.
    from kb_pipeline.utils import count_tokens
    picture = "<table><tr><td><img src='figure.png'/></td></tr></table>"
    for n in range(1, 2 * budget):
        line = ('| Sensor A | ' if bars else 'Sensor A ') + ' '.join(['inspection'] * n) + (' | pending |' if bars else ' pending')
        texts = chunked('\n'.join([picture, SOURCE_TEXT_LABEL, line]), budget)
        assert sum(picture in text.splitlines() for text in texts) == 1
        assert not [text for text in texts if '列1:' in text or '列2:' in text]
        assert max(count_tokens(text) for text in texts) <= budget
        assert all(SOURCE_TEXT_LABEL in text.splitlines() for text in texts if 'inspection' in text)
        assert nonblank(''.join(''.join(after_the_label(text) or []) for text in texts)) == nonblank(line)


HEADLIKE = ['| Name | Zhang San |', 'TITLE: Senior Engineer', 'HEADER: Grade | Band', 'ROWS: 2'] + [
    f'Line {i}: ' + ' '.join(['remarks on the inspection'] * 12) for i in range(8)]       # source text, some of it like head lines


@pytest.mark.parametrize('budget', [128, 400])
@pytest.mark.parametrize('own', ["<table><tr><td><img src='figure.png'/></td></tr></table>",
                                 '<table><tr><td>' + ' '.join(f'reading {i} | value {i}' for i in range(60)) + '</td></tr></table>'],
                         ids=['a picture', 'markup that did not convert'])
def test_a_line_of_source_text_that_opens_like_a_head_line_stays_where_it_is_printed(own, budget):
    # A table without a row above the label had its head lines looked for in the whole text: a line of the source text
    # opening with TITLE: was carried in every chunk above the label, and one opening with HEADER: named the cells of
    # the table's own line and was in no chunk itself. The head is looked for above the label only.
    texts = chunked('\n'.join([own, SOURCE_TEXT_LABEL, *HEADLIKE]), budget)
    assert len(texts) > 1 and not [text for text in texts if 'Grade:' in text or 'Band:' in text]
    kept = [line for text in texts for line in after_the_label(text) or []]
    assert [kept.count(line) for line in HEADLIKE] == [1] * len(HEADLIKE)
    assert not [text for text in texts if {'TITLE: Senior Engineer', 'ROWS: 2'} & set(text.split(SOURCE_TEXT_LABEL)[0].splitlines())]


@pytest.mark.parametrize('budget', [128, 400])
def test_the_head_lines_above_the_label_still_head_every_chunk(budget):
    picture = "<table><tr><td><img src='figure.png'/></td></tr></table>"
    texts = chunked('\n'.join(['TITLE: Pressure readings', picture, SOURCE_TEXT_LABEL, *HEADLIKE]), budget)
    assert len(texts) > 1 and all(text.startswith('TITLE: Pressure readings\n') for text in texts)
    assert sum(picture in text.splitlines() for text in texts) == 1


def visual(lines, budget):
    block = ParsedBlock(parser='pdf', parser_profile='p', doc_type='pdf', block_type='image', block_id='v', page_idx=1,
                        text='\n'.join(lines), visual_ref='figure.png')
    return [chunk.text for chunk in blocks_to_chunks(kb_id='k', file_key=1, content_version='v', parser_profile='p',
                                                     blocks=[block], max_tokens=budget, overlap_tokens=0)]


@pytest.mark.parametrize('budget', [128, 400])
@pytest.mark.parametrize('reading', [[], ['VISUAL SUMMARY: A picture of a table.', 'FACTS: Sensor A reads 42 kPa.']],
                         ids=['source text alone', 'after the reading of the picture'])
def test_the_source_text_of_a_picture_is_cut_as_text(reading, budget):
    # Lines printed with bars made a table of the picture's text, and a long one was cut by cell under column names.
    # They are cut as text now, and a chunk that starts inside them carries the label, as a table's chunk does.
    from kb_pipeline.utils import count_tokens
    for n in range(1, 2 * budget, 5):
        kept = ['| Sensor A | 42 kPa |', '| Sensor B | ' + ' '.join(['inspection'] * n) + ' |']
        texts = visual([*reading, SOURCE_TEXT_LABEL, *kept], budget)
        assert not [text for text in texts if '列1:' in text or '列2:' in text]
        assert max(count_tokens(text) for text in texts) <= budget
        assert all(SOURCE_TEXT_LABEL in text.splitlines() for text in texts if 'Sensor' in text or 'inspection' in text)
        assert nonblank(''.join(''.join(after_the_label(text) or []) for text in texts)) == nonblank(''.join(kept))
        assert sum(line in text.splitlines() for text in texts for line in reading) == len(reading)


@pytest.mark.parametrize('budget', [128, 400])
def test_a_line_of_the_source_text_of_a_picture_that_opens_like_a_title_stays_where_it_is_printed(budget):
    # The title and caption every piece carries were looked for in the whole text: a line of the source text opening
    # with TITLE: or CAPTION: was carried in every piece above the label. They are looked for above the label only.
    lines = ['CAPTION: Figure 2 Org chart', 'VISUAL SUMMARY: An organisation chart.', SOURCE_TEXT_LABEL,
             '| Name | Zhang San |', 'TITLE: Senior Engineer', 'CAPTION: Board of directors'] + [
        f'Line {i}: ' + ' '.join(['remarks on the inspection'] * 12) for i in range(8)]
    texts = visual(lines, budget)
    assert len(texts) > 1 and all(text.startswith('CAPTION: Figure 2 Org chart\n') for text in texts)
    kept = [line for text in texts for line in after_the_label(text) or []]
    assert [kept.count(line) for line in lines[3:]] == [1] * len(lines[3:])
    assert sum(text.count('Senior Engineer') + text.count('Board of directors') for text in texts) == 2


def test_a_table_in_the_reading_of_a_picture_is_still_cut_as_a_table():
    rows = [f'| Pump {i} | {i * 7} kPa |' for i in range(60)]
    texts = visual(['VISUAL SUMMARY: Readings of the week.', '| Device | Pressure |', '| --- | --- |', *rows,
                    SOURCE_TEXT_LABEL, 'Calibration pending'], 128)
    assert len(texts) > 2
    assert all('| Device | Pressure |\n| --- | --- |\n| Pump' in text for text in texts if 'Pump' in text)
    assert after_the_label(texts[-1]) == ['Calibration pending']


# ---------------------------------------------------------------- what each rule changes (mutation check)
def test_a_caption_whose_baseline_dips_into_the_place_is_not_read(tmp_path):
    # Its baseline one point inside the place, its middle above it: a line of the page over the place.
    path = printed(tmp_path, cells(TWO_PAGES[0]), [(40, 51, 'Table 3 Readings (continued)')] + cells(TWO_PAGES[1]))
    assert after_the_label(parsed(tmp_path, cut_row(), path)[1][0].text) is None


def test_the_notes_of_a_part_are_no_row(tmp_path):
    # As for its caption (test_the_caption_of_a_part_is_no_row): the place of the part's notes is known.
    payload = cut_row()
    pages = payload['middle_json']['pdf_info']
    notes = {'type': 'table_footnote', 'bbox': [30, 184, 270, 198], 'lines': []}
    pages[1]['preproc_blocks'][0]['blocks'].append(notes)
    pages[1]['para_blocks'][0]['blocks'].append({**notes, 'lines_deleted': True})
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells(TWO_PAGES[1]) + [(40, 194, 'Readings in kPa at rest')])
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) is None
    del pages[1]['preproc_blocks'][0]['blocks'][1]                            # its place not known: its text is kept
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['Readings in kPa at rest']


@pytest.mark.parametrize('read,shown', [
    ('Operator’s guide', "Operator's guide"),
    ('“normal” mode', '"normal" mode'),
    ('pass–fail', 'pass-fail'),
])
def test_quotation_marks_and_dashes_the_recogniser_spells_otherwise_are_read(read, shown, tmp_path):
    payload = document([TWO_PAGES[0], [BRAVO_REST, ['Golf', read]]], [HEAD, ALPHA, BRAVO, ['Golf', read]])
    row = [(40, 100, 'Golf'), (140, 100, shown, {'fontname': pymupdf.Font('cjk')})]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + row)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) is None


def touching(x, y, *pieces):
    """Pieces printed one right after the other, a piece (text, size, rise) set smaller and higher when asked."""
    out = []
    for text, size, rise in pieces:
        out.append((x, y - rise, text, {'fontsize': size}))
        x += pymupdf.Font('helv').text_length(text, fontsize=size)
    return out


@pytest.mark.parametrize('read,kept', [
    (['Golf', '3 m²/s'], None),             # read with its raised mark: the value is the table's
    (['Golf', '3 m/s'], None),              # read without it: a raised mark of one character is not judged
])
def test_a_raised_mark_inside_a_value_is_read_with_it_or_without_it(read, kept, tmp_path):
    payload = document([TWO_PAGES[0], [BRAVO_REST, read]], [HEAD, ALPHA, BRAVO, read])
    row = [(40, 100, 'Golf')] + touching(140, 100, ('3 m', 8, 0), ('2', 5, 3), ('/s', 8, 0))
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + row)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == kept


def test_a_raised_exponent_of_two_characters_is_looked_up_as_text(tmp_path):
    # Two characters can be looked up in the table: an exponent the recogniser dropped keeps its line.
    read = ['Golf', '10']
    payload = document([TWO_PAGES[0], [BRAVO_REST, read]], [HEAD, ALPHA, BRAVO, read])
    row = [(40, 100, 'Golf')] + touching(140, 100, ('10', 8, 0), ('-3', 5, 3))
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + row)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['Golf 10-3']


def test_a_raised_mark_before_a_value_is_a_mark_of_its_line(tmp_path):
    read = ['Golf', '12.5']
    payload = document([TWO_PAGES[0], [BRAVO_REST, read]], [HEAD, ALPHA, BRAVO, read])
    row = [(35, 97, 'a', {'fontsize': 5}), (40, 100, 'Golf'), (140, 100, '12.5')]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + row)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) is None


def test_a_subscript_does_not_lower_the_line(tmp_path):
    # The line stands on the baseline of its largest text, not on the 2 of CO2 set lower: the 7 set smaller on that
    # baseline is a value, and the recogniser lost it. (The 7 is drawn first: MuPDF writes no gap before it.)
    read = ['CO2', '']
    payload = document([TWO_PAGES[0], [BRAVO_REST, read]], [HEAD, ALPHA, BRAVO, read])
    row = [(140, 100, '7', {'fontsize': 6})] + touching(40, 100, ('CO', 8, 0), ('2', 5, -2))
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + row)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['CO2 7']


@pytest.mark.parametrize('seven', [
    (140, 100, '7', {'fontsize': 6}),       # smaller, on the line: no mark
    (140, 98, '7'),                         # set two points higher, as large: no mark
])
def test_a_digit_is_a_raised_mark_only_when_set_smaller_and_higher(seven, tmp_path):
    read = ['Golf', '']
    payload = document([TWO_PAGES[0], [BRAVO_REST, read]], [HEAD, ALPHA, BRAVO, read])
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + [(40, 100, 'Golf'), seven])
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['Golf 7']


def test_a_line_is_matched_with_the_row_that_holds_most_of_its_words(tmp_path):
    # Both rows hold "Pump"; the second line is the row of "outlet", which lacks its 7.
    read = [['Pump', 'inlet', '7'], ['Pump', 'outlet', '']]
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    shown = [['Pump', 'inlet', '7'], ['Pump', 'outlet', '7']]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST, *shown]))
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['Pump outlet 7']


def test_glyphs_that_touch_are_taken_apart_where_only_another_row_holds_them_together(tmp_path):
    # "7" and "5" are two cells set without a gap; the 5 of Gauge was not read, and Hotel holds a 75 of its own.
    read = [['Gauge', '7', ''], ['Hotel', '75', '']]
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    gauge = [(40, 100, 'Gauge'), (140, 100, '7'), (140 + pymupdf.Font('helv').text_length('7', fontsize=8), 100, '5',
                                                     {'fontname': 'cour'})]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + gauge + [(40, 120, 'Hotel'), (140, 120, '75')])
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['Gauge 75']


def test_a_value_printed_in_one_row_and_read_in_the_next_keeps_nothing(tmp_path):
    # A cell merged over two rows, printed at the height of the first and read into the second.
    read = [['Golf', ''], ['Hotel', '7']]
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST, ['Golf', '7'], ['Hotel', '']]))
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) is None


@pytest.mark.parametrize('prose', [False, True])
def test_of_a_digit_fewer_rows_lack_than_lines_show_no_line_is_kept(prose, tmp_path):
    # Golf and Gauge lack a 7, Hotel holds one, and India's 8 was read as 7 (a cell of one sign its line does not
    # print: that line tells nothing). The reading lacks one 7, not two, and which of the two lines lacks it is not
    # known: neither is kept. A 7 in a line kept for its words is no cell of the table and does not count.
    read = [['Golf', ''], ['Gauge', ''], ['Hotel', '7'], ['India', '7']]
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    shown = [['Golf', '7'], ['Gauge', '7'], ['Hotel', '7'], ['India', '8']]
    extra = [(40, 180, 'Valve 7 closes at the limit')] if prose else []
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST, *shown]) + extra)
    kept = ['Valve 7 closes at the limit'] if prose else None
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == kept


def test_lines_of_single_values_keep_nothing_where_a_cell_was_read_otherwise(tmp_path):
    # No line has a word: the counts decide, and a check mark the text layer spells as a letter leaves them undecided.
    read = [['1', '✓'], ['2', '✓'], ['3', '']]
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST, ['1', 'P'], ['2', 'P'], ['3', '7']]))
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) is None


# ---------------------------------------------------------------- what the place prints, line by line (fourth review)
ROWS = [BRAVO_REST] + [[name, f'reading {i}'] for i, name in enumerate(NAMES[:7], 3)]     # page 2, read whole


@pytest.mark.parametrize('size', [40, 20])
def test_a_watermark_over_the_rows_stands_on_a_line_of_its_own(size, tmp_path):
    # A light watermark set far larger than the rows: its height took in the rows around it, and they were kept again
    # glued to it. It stands on a line of its own now: its own text is kept, as on a first page; no row is repeated.
    payload = document([TWO_PAGES[0], ROWS], [HEAD, ALPHA, BRAVO, *ROWS[1:]])
    mark = (60, 150, 'DRAFT', {'fontsize': size, 'color': (.85, .85, .85)})
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells(ROWS) + [mark])
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['DRAFT']


def tall_glyph(path, x, y):
    """The PDF at path with a 'P' printed at (x, y) of its second page in a Type3 font whose glyph box reaches three
    times its size under the baseline, as a sum sign of a TeX extension font does."""
    doc = pymupdf.open(path)
    page = doc[1]
    xrefs = []
    for body, stream in [('<<>>', b'500 0 0 -3000 450 700 d1 50 0 400 700 re f'),
                         ('<<>>', b'/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /T3 def '
                                  b'1 begincodespacerange <00> <FF> endcodespacerange 1 beginbfchar <50> <0050> '
                                  b'endbfchar endcmap CMapName currentdict /CMap defineresource pop end end'),
                         ('<<>>', f'BT /T3 8 Tf 1 0 0 1 {x} {page.rect.height - y} Tm <50> Tj ET'.encode())]:
        xrefs.append(doc.get_new_xref())
        doc.update_object(xrefs[-1], body)
        doc.update_stream(xrefs[-1], stream)
    font = doc.get_new_xref()
    doc.update_object(font, f'<< /Type /Font /Subtype /Type3 /FontBBox [0 -3000 500 700] /FontMatrix [0.001 0 0 0.001 0 0]'
                            f' /CharProcs << /P {xrefs[0]} 0 R >> /Encoding << /Differences [80 /P] >> /FirstChar 80'
                            f' /LastChar 80 /Widths [500] /ToUnicode {xrefs[1]} 0 R >>')
    kind, value = doc.xref_get_key(page.xref, 'Resources')
    if kind == 'xref':
        doc.xref_set_key(int(value.split()[0]), 'Font/T3', f'{font} 0 R')
    else:
        doc.xref_set_key(page.xref, 'Resources/Font/T3', f'{font} 0 R')
    doc.xref_set_key(page.xref, 'Contents', '[' + ' '.join(f'{c} 0 R' for c in page.get_contents() + [xrefs[2]]) + ']')
    out = path.with_name('tall.pdf')
    doc.save(out)
    doc.close()
    return out


@pytest.mark.parametrize('delta,kept', [(['Delta', 'reading 4 P'], None), (['Delta', 'P'], ['Delta reading 4'])])
def test_a_glyph_whose_box_reaches_over_the_rows_under_it_holds_no_more_than_its_line(delta, kept, tmp_path):
    # The rows under such a glyph were held on its line, and the names of one column, set one over the other, were
    # joined into one word the table lacks. Every row read, nothing is kept; the row under it not read, that row's
    # line is kept, and only that line.
    rows = [row if row[0] != 'Delta' else delta for row in ROWS]
    payload = document([TWO_PAGES[0], rows], [HEAD, ALPHA, BRAVO, *rows[1:]])
    path = tall_glyph(printed(tmp_path, cells(TWO_PAGES[0]), cells(ROWS)), 190, 100)
    with pymupdf.open(path) as doc:
        glyph = [span for block in doc[1].get_text('dict')['blocks'] for line in block.get('lines', [])
                 for span in line['spans'] if span['text'] == 'P']
    assert glyph and glyph[0]['bbox'][3] - glyph[0]['origin'][1] > 20           # down over the next row
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == kept


def test_text_printed_over_other_text_is_not_one_word_with_it(tmp_path):
    # A value set over another one on the same line (a correction stamped over it): each is looked up on its own.
    read = [['Golf', 'open'], ['Hotel', 'shut']]
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST, *read]) + [(142, 100, 'shut')])
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) is None


def text_table(rows, bar, rule, widths=(10, 18)):
    """A table printed as text, each line one span: a rule, the rows between bars, a rule."""
    return [rule] + [bar + bar.join(' ' + cell.ljust(width - 1) for cell, width in zip(row, widths)) + bar
                     for row in rows] + [rule]


CODES = [[f'C{i:03d}', f'reading {i} kPa'] for i in range(1, 9)]


@pytest.mark.parametrize('bar,rule,font', [('|', '+' + '-' * 10 + '+' + '-' * 18 + '+', 'cour'),
                                           ('│', '├' + '─' * 10 + '┼' + '─' * 18 + '┤', pymupdf.Font('cjk'))])
@pytest.mark.parametrize('lost', [False, True])
def test_the_bars_and_rules_of_a_table_printed_as_text_are_no_text_the_table_lacks(bar, rule, font, lost, tmp_path):
    # The recogniser reads the cells without the bars and rules. Every cell read: nothing is kept (the lines were all
    # kept again). A value it did not read keeps its line.
    read = [row if not lost or row[0] != 'C006' else ['C006', 'reading'] for row in CODES]
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    lines = text_table(CODES, bar, rule)
    shown = [(40, 100 + 11 * i, line, {'fontname': font, 'fontsize': 7}) for i, line in enumerate(lines)]
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + shown)
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ([lines[6]] if lost else None)


@pytest.mark.parametrize('fill', [' ' + '.' * 20, ' ' + '_' * 12, ' ' + '. ' * 10])
@pytest.mark.parametrize('lost', [False, True])
def test_dot_leaders_and_blanks_to_fill_in_are_no_text_the_table_lacks(fill, lost, tmp_path):
    items = [[f'Account item {i}', f'{i * 1234:,}'] for i in range(1, 7)]
    read = [row if not lost or row[0] != 'Account item 4' else [row[0], ''] for row in items]
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    shown = ([(40, 100 + 12 * r, label + fill, {'fontsize': 7}) for r, (label, _) in enumerate(items)]
             + [(220, 100 + 12 * r, amount, {'fontsize': 7}) for r, (_, amount) in enumerate(items)])
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST]) + shown)
    kept = [f'Account item 4{fill} 4,936'] if lost else None
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == kept


def test_one_ellipsis_is_no_leader(tmp_path):
    # Three dots, or one ellipsis glyph, are text: a value that ends with one is looked up with it.
    read = [['Golf', 'see note'], ['Hotel', 'and so on']]
    payload = document([TWO_PAGES[0], [BRAVO_REST, *read]], [HEAD, ALPHA, BRAVO, *read])
    path = printed(tmp_path, cells(TWO_PAGES[0]), cells([BRAVO_REST, ['Golf', 'see note'], ['Hotel', 'and so on...']]))
    assert after_the_label(parsed(tmp_path, payload, path)[1][0].text) == ['Hotel and so on...']


def test_the_caption_and_note_places_of_a_part_on_a_long_page_are_put_back_as_well():
    block = ParsedBlock(parser='mineru', parser_profile='p', doc_type='pdf', block_type='table', text='| a | b |',
                        table_markdown='| a | b |', block_id='t', page_idx=1, bbox=[0, 0, 1000, 1000],
                        metadata={'page_end': 2, 'table_continuation_regions': [
                            {'page': 2, 'bbox': [100, 0, 900, 500], 'notes': [[100, 0, 900, 50]], 'reading': {}}]})
    tile = dict(page=1, tiled=True, width=600, height=4000)
    restore_page_coordinates([block], [dict(tile, y0=0, y1=2000), dict(tile, y0=2000, y1=4000)])
    region = block.metadata['table_continuation_regions'][0]
    assert region['bbox'] == [100.0, 500.0, 900.0, 750.0] and region['notes'] == [[100.0, 500.0, 900.0, 525.0]]
