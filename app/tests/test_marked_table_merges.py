"""A table printed over several pages comes back from the recogniser as one table on its first page. Its last page
used to be found by comparing rows only: the merged rows had to be the rows of the parts, one part after the other.
The recogniser does more than that when it merges: it joins a row the page break cut in two, and it decides by itself
how many repeated header rows to drop. Such a table had no last page, so its citations named the first page alone.

The recogniser leaves a mark of every merge: the part it merged away stays as the first block of its page, emptied.
Where comparing rows finds nothing, these marks are read. The first group of tests fails on the code before the
change; the others pin what the marks may not decide and what was left as it was."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import mock

import pymupdf
import pytest

from kb_pipeline.chunking.chunker import blocks_to_chunks
from kb_pipeline.parsers.mineru_pdf import mineru_pdf_blocks
from kb_pipeline.parsers.mineru_quality import (_marked_table_ends, _merge_mark, _merged_table_ends, _reading,
                                                merge_table_placeholders, recover_pdf_items)
from kb_pipeline.pipeline.parse_job import _payload_for_chunk
from kb_search.text import place

BOX = [30, 50, 270, 200]            # where the table stands on a 300 x 500 page
LOWER = [30, 250, 270, 400]         # a second table lower on the same page
PLACE = [100, 100, 900, 400]        # BOX in thousandths of the page, as the content list gives it

HEAD = ['Name', 'Meaning']
ALPHA = ['Alpha', 'first reading']
BRAVO_TOP, BRAVO_REST = ['Bravo', 'second reading, taken'], ['', 'after the restart']
BRAVO = ['Bravo', 'second reading, taken after the restart']
CHARLIE = ['Charlie', 'third reading']
DELTA = ['Delta', 'fourth reading']


def html(rows):
    return '<table>' + ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows) + '</table>'


def table(image, rows, box=BOX):
    return {'type': 'table', 'bbox': box, 'blocks': [{'type': 'table_body', 'bbox': box, 'lines': [{'spans': [
        {'type': 'table', 'image_path': image, 'html': html(rows)}]}]}]}


def gone(box=BOX):
    """What is left of a part the recogniser merged into the table before it."""
    return {'type': 'table', 'bbox': box, 'blocks': [{'type': 'table_body', 'bbox': box, 'lines': [],
                                                      'lines_deleted': True}]}


def words(text='A paragraph of the document.'):
    return {'type': 'text', 'bbox': [30, 420, 270, 440], 'lines': [{'spans': [{'type': 'text', 'content': text}]}]}


def document(parts, merged, marks=True):
    """One table over len(parts) pages: the parts as printed, the merged table on the first page, and on every later
    page the emptied part and the content list's empty entry for it."""
    items, pages = [], []
    for i, rows in enumerate(parts):
        items.append({'type': 'table', 'page_idx': i, 'bbox': PLACE, 'img_path': 'images/p0.jpg' if i == 0 else '',
                      'table_caption': [], 'table_footnote': [], **({'table_body': html(merged)} if i == 0 else {})})
        pages.append({'page_idx': i, 'page_size': [300, 500], 'preproc_blocks': [table(f'p{i}.jpg', rows)],
                      'para_blocks': [table('p0.jpg', merged)] if i == 0 else [gone()] if marks else []})
    return {'content_list': items, 'middle_json': {'pdf_info': pages}}


def cut_row():
    """The page break runs through the row "Bravo"; the recogniser joined its two halves."""
    return document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE]], [HEAD, ALPHA, BRAVO, CHARLIE])


def source(tmp_path, *pages):
    """A PDF with the given lines of text inside the table's place on each page."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page(width=300, height=500)
        for row, line in enumerate(lines):
            for column, cell in enumerate(line):
                page.insert_text((40 + 100 * column, 80 + 20 * row), cell, fontsize=8)
    path = tmp_path / 'source.pdf'
    doc.save(path)
    doc.close()
    return path


def recovered(payload, path=None):
    return merge_table_placeholders(recover_pdf_items(payload['content_list'], payload), path)


def ranges(payload):
    return [item.get('source_page_end') for item in recover_pdf_items(payload['content_list'], payload)]


# ---------------------------------------------------------------- what the change adds
def test_a_row_cut_by_the_page_break_no_longer_hides_the_last_page(tmp_path):
    payload = cut_row()
    assert _merged_table_ends(payload) == {}                     # comparing rows: the first part is no prefix
    out = recovered(payload, source(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE]))
    assert len(out) == 1                                         # the empty entry of page 2 is folded into the table
    assert out[0]['source_page_end'] == 2
    assert out[0]['_pdf_merged_table_sources'] == [{'page': 2, 'bbox': PLACE}]
    assert out[0]['table_body'] == html([HEAD, ALPHA, BRAVO, CHARLIE])


@pytest.mark.parametrize('parts,merged', [
    # the recogniser kept the repeated header row of page 2 as a row of the table
    ([[HEAD, ALPHA], [HEAD, CHARLIE]], [HEAD, ALPHA, HEAD, CHARLIE]),
    # a header of two rows, both dropped from page 2 (the row comparison drops one)
    ([[HEAD, ['', 'unit'], ALPHA], [HEAD, ['', 'unit'], CHARLIE]], [HEAD, ['', 'unit'], ALPHA, CHARLIE]),
    # page 2 holds nothing but the rest of the cut row: the merged table has as many rows as its first part
    ([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST]], [HEAD, ALPHA, BRAVO]),
])
def test_other_ways_the_recogniser_joins_the_parts(parts, merged):
    payload = document(parts, merged)
    assert _merged_table_ends(payload) == {}
    assert ranges(payload) == [2, None]


@pytest.mark.parametrize('written,rewritten', [
    # The recogniser writes a cell's text as it stands. MinerU rewrites the table it merges rows into with another
    # parser than the one that reads the parts here, and the two take an ampersand differently.
    ('GET /items?page=1&lang=en', 'GET /items?page=1⟨=en'),           # the rewrite read the reference "&lang;"
    ('GET /items?x=1&region=eu', 'GET /items?x=1&amp;region=eu'),          # text to the rewrite, "&reg;" + "ion" here
    ('read(Buffer &in, size_t &num)', 'read(Buffer ∈, size_t #)'),
    ('Alpha &Beta', 'Alpha Β'),                                       # a reference that stands for a letter
    ('R&D at p<0.05', 'R&amp;D at p&lt;0.05'),                             # nothing but the rewrite's own escaping
    ('&#20013;&#25991; text', '中文 text'),                        # a reference by number is one to both
    ('x &NotEqualTilde; y', 'x ≂̸ y'),                                # one reference, two characters
], ids=['a reference to the rewrite', 'a reference to this reader', 'two references', 'a letter', 'escaped only',
        'by number', 'two characters'])
def test_an_ampersand_in_a_cell_does_not_hide_the_last_page(written, rewritten):
    payload = document([[HEAD, ALPHA, [written, 'second reading, taken']], [BRAVO_REST, CHARLIE]],
                       [HEAD, ALPHA, [rewritten, 'second reading, taken after the restart'], CHARLIE])
    assert ranges(payload) == [2, None]


def test_a_row_cut_at_a_later_break_after_a_page_that_continues_row_by_row():
    # comparing rows takes page 2, whose rows follow those of page 1, and stops at the row the break between pages 3
    # and 4 cut. What it took on the way is no result of its own, and nothing keeps the marks from the whole range
    payload = document([[HEAD, ALPHA], [CHARLIE], [BRAVO_TOP], [BRAVO_REST, DELTA]], [HEAD, ALPHA, CHARLIE, BRAVO, DELTA])
    assert _merged_table_ends(payload) == {}
    assert ranges(payload) == [4, None, None, None]


@pytest.mark.parametrize('first,last', [
    (ALPHA, ['Гамма', 'третье чтение']),            # characters a reference can stand for, and no ampersand
    (['R&D', 'first reading'], ['§§', '±']),                                # more of them than one ampersand leaves
    (['R&D', 'first reading'], ['Zq', '']),                                # an ampersand excuses no letter
], ids=['no ampersand', 'more than an ampersand leaves', 'letters'])
def test_an_ampersand_lets_no_text_of_an_unmarked_page_through(first, last):
    # the row of page 3 is in the table, and the mark of page 3 is missing
    payload = document([[HEAD, first, BRAVO_TOP], [BRAVO_REST, CHARLIE], [last]], [HEAD, first, BRAVO, CHARLIE, last])
    payload['middle_json']['pdf_info'][2]['para_blocks'] = []
    assert ranges(payload) == [None, None, None]


def test_a_table_over_three_pages(tmp_path):
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]], [HEAD, ALPHA, BRAVO, CHARLIE, DELTA])
    payload['content_list'][2]['table_footnote'] = ['Readings in kPa.']
    payload['content_list'][2]['_pdf_table_note_sources'] = [{'page': 3, 'bbox': [100, 405, 800, 430], 'text': 'Readings in kPa.'}]
    original = deepcopy(payload)
    out = recovered(payload, source(tmp_path, [], [BRAVO_REST, CHARLIE], [DELTA]))
    assert len(out) == 1 and out[0]['source_page_end'] == 3
    assert [r['page'] for r in out[0]['_pdf_merged_table_sources']] == [2, 3]
    assert out[0]['table_footnote'] == ['Readings in kPa.']                  # the note of the last part goes with it
    assert out[0]['_pdf_table_note_sources'][0]['text'] == 'Readings in kPa.'
    assert payload == original                                               # the recogniser's result is not written to


def test_the_range_reaches_the_citation_and_nothing_private_reaches_the_index(tmp_path):
    path = source(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE])
    with mock.patch('kb_pipeline.parsers.mineru_pdf.call_mineru_sync', return_value=cut_row()):
        blocks = mineru_pdf_blocks(mineru_url='unused', path=path, cache_dir=tmp_path)
    assert len(blocks) == 1
    block = blocks[0]
    assert block.metadata['page_end'] == 2
    assert [r['page'] for r in block.metadata['source_regions']] == [1, 2]
    assert all(set(region) == {'page', 'bbox'} for region in block.metadata['source_regions'])
    assert not [key for key in block.metadata['source_item'] if key.startswith('_merged_table')]
    assert '_pdf_marked_table_sources' not in block.metadata['source_item']      # the readings are working data
    chunks = blocks_to_chunks(kb_id='k', file_key=1, content_version='v', parser_profile='p', blocks=blocks,
                              max_tokens=400, overlap_tokens=80)
    settings = SimpleNamespace(cache_dir=tmp_path, embedding_model_id='m')
    row = {'kb_id': 'k', 'file_key': 1, 'source_path': 'r/source.pdf', 'rel_path': 'source.pdf', 'filename': 'source.pdf',
           'dir': '', 'content_version': 'v', 'size': 1, 'mtime': 1, 'mime_type': 'application/pdf'}
    payloads = [_payload_for_chunk(settings, row, chunk, len(chunks)) for chunk in chunks]
    assert [place(payload) for payload in payloads] == ['pages 1–2']
    assert [[region['page'] for region in payload['source_regions']] for payload in payloads] == [[1, 2]]
    assert all(set(region) == {'page', 'bbox'} for payload in payloads for region in payload['source_regions'])
    assert not any(key.startswith('table_continuation') for payload in payloads for key in payload)
    assert 'second reading, taken after the restart' in chunks[0].text


# ---------------------------------------------------------------- what the marks may not decide
def unresolved(change, payload):
    items, pages = payload['content_list'], payload['middle_json']['pdf_info']
    merged = [HEAD, ALPHA, BRAVO, CHARLIE]
    if change == 'text_after_the_table':
        pages[0]['para_blocks'].append(words())
    elif change == 'text_before_the_part':
        pages[1]['para_blocks'].insert(0, words())
    elif change == 'another_table_at_the_foot_of_the_page':          # it is that table the next page was merged into
        pages[0]['para_blocks'].append(table('q.jpg', [HEAD, DELTA], LOWER))
        pages[0]['preproc_blocks'].append(table('q.jpg', [HEAD, DELTA], LOWER))
    elif change == 'part_not_merged_away':
        pages[1]['para_blocks'] = [table('p1.jpg', [BRAVO_REST, CHARLIE])]
    elif change == 'part_only_half_emptied':
        pages[1]['para_blocks'][0]['blocks'].append({'type': 'table_footnote', 'bbox': [30, 205, 270, 215],
                                                     'lines': [{'spans': [{'type': 'text', 'content': 'A note.'}]}]})
    elif change == 'part_without_parts':
        pages[1]['para_blocks'][0]['blocks'] = []
    elif change == 'no_marks':
        pages[1]['para_blocks'] = []
    elif change == 'page_missing':
        pages[1]['page_idx'] = 2
    elif change == 'two_entries_for_the_table':
        items.insert(0, deepcopy(items[0]))
    elif change == 'entry_with_another_body':
        items[0]['table_body'] = html(merged[:-1])
    elif change == 'entry_without_its_picture':
        items[0]['img_path'] = ''
    elif change == 'no_part_at_that_place':
        pages[1]['preproc_blocks'][0]['bbox'] = LOWER
    elif change == 'two_parts_at_that_place':
        pages[1]['preproc_blocks'].append(table('x.jpg', [BRAVO_REST, CHARLIE]))
    elif change == 'part_without_a_picture':
        pages[1]['preproc_blocks'] = [table('', [BRAVO_REST, CHARLIE])]
    elif change == 'first_part_twice':
        pages[0]['preproc_blocks'].append(table('p0.jpg', [HEAD, ALPHA, BRAVO_TOP], LOWER))
    elif change == 'first_part_missing':
        pages[0]['preproc_blocks'] = []
    elif change == 'nothing_taken_in':                               # the table still has the rows of its first part
        pages[0]['para_blocks'] = [table('p0.jpg', [HEAD, ALPHA, BRAVO_TOP])]
        items[0]['table_body'] = html([HEAD, ALPHA, BRAVO_TOP])
    elif change == 'more_rows_than_the_parts_have':
        longer = merged + [DELTA, DELTA]
        pages[0]['para_blocks'] = [table('p0.jpg', longer)]
        items[0]['table_body'] = html(longer)
    elif change == 'fewer_rows_than_the_first_part':
        pages[0]['para_blocks'] = [table('p0.jpg', [HEAD, BRAVO])]
        items[0]['table_body'] = html([HEAD, BRAVO])
    elif change == 'more_rows_and_no_more_text':
        longer = merged + [['', ''], ['', '']]
        pages[0]['para_blocks'] = [table('p0.jpg', longer)]
        items[0]['table_body'] = html(longer)
    elif change == 'two_tables_in_the_block':                        # the second one without a word of its own
        pages[0]['para_blocks'][0]['blocks'].append(table('q.jpg', [['', '']])['blocks'][0])
    elif change == 'part_marked_and_not_emptied':                    # no record the recogniser writes
        pages[1]['para_blocks'] = [table('p1.jpg', [BRAVO_REST, CHARLIE])]
        pages[1]['para_blocks'][0]['blocks'][0]['lines_deleted'] = True
    elif change == 'table_itself_marked':
        pages[0]['para_blocks'][0]['blocks'][0]['lines_deleted'] = True
    elif change == 'table_without_a_picture':
        pages[0]['para_blocks'] = [table('', merged)]
        pages[0]['preproc_blocks'] = [table('', [HEAD, ALPHA, BRAVO_TOP])]
        items[0]['img_path'] = ''
    elif change == 'text_its_parts_do_not_have':                     # as many rows as the parts, one of them from elsewhere
        other = [HEAD, ALPHA, BRAVO, DELTA]
        pages[0]['para_blocks'] = [table('p0.jpg', other)]
        items[0]['table_body'] = html(other)
    elif change == 'parts_is_a_number':
        pages[1]['para_blocks'][0]['blocks'] = 7
    elif change == 'body_is_not_text':
        items[0]['table_body'] = [html(merged)]
    else:
        raise AssertionError(change)
    return payload


@pytest.mark.parametrize('change', [
    'text_after_the_table', 'text_before_the_part', 'another_table_at_the_foot_of_the_page', 'part_not_merged_away',
    'part_only_half_emptied', 'part_without_parts', 'no_marks', 'page_missing', 'two_entries_for_the_table',
    'entry_with_another_body', 'entry_without_its_picture', 'no_part_at_that_place', 'two_parts_at_that_place',
    'part_without_a_picture', 'first_part_twice', 'first_part_missing', 'nothing_taken_in',
    'more_rows_than_the_parts_have', 'fewer_rows_than_the_first_part', 'more_rows_and_no_more_text',
    'two_tables_in_the_block', 'part_marked_and_not_emptied', 'table_itself_marked', 'table_without_a_picture', 'text_its_parts_do_not_have',
    'parts_is_a_number', 'body_is_not_text'])
def test_where_the_marks_do_not_settle_it_nothing_is_written(change, tmp_path):
    payload = unresolved(change, cut_row())
    items = payload['content_list']
    path = source(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE])
    out = recovered(payload, path)
    assert [item.get('source_page_end') for item in out] == [None] * len(items)     # no range, every entry kept
    assert not any(key.startswith('_merged_table') or key in ('_pdf_merged_table_sources', '_pdf_marked_table_sources')
                   for item in out for key in item)


def test_text_after_a_part_in_the_middle_leaves_the_whole_table_without_a_range():
    # page 3 was merged into a block of page 2, and the marks do not say into which: half a range would be a wrong one
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]], [HEAD, ALPHA, BRAVO, CHARLIE, DELTA])
    payload['middle_json']['pdf_info'][1]['para_blocks'].append(words('Restored caption.'))
    assert ranges(payload) == [None, None, None]


@pytest.mark.parametrize('change', ['part_only_half_emptied', 'part_marked_and_not_emptied', 'part_not_merged_away',
                                    'part_without_parts', 'no_marks', 'page_missing', 'text_before_the_part',
                                    'no_part_at_that_place', 'two_parts_at_that_place', 'part_without_a_picture'])
def test_a_page_whose_mark_is_missing_leaves_the_whole_table_without_a_range(change, tmp_path):
    # pages 1 and 2 are marked as they should be; the row of page 3 is in the table and its mark is not as it should be
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]], [HEAD, ALPHA, BRAVO, CHARLIE, DELTA])
    pages = payload['middle_json']['pdf_info']
    if change == 'part_only_half_emptied':
        pages[2]['para_blocks'][0]['blocks'].append({'type': 'table_footnote', 'bbox': [30, 205, 270, 215],
                                                     'lines': [{'spans': [{'type': 'text', 'content': 'A note.'}]}]})
    elif change == 'part_marked_and_not_emptied':
        pages[2]['para_blocks'] = [table('p2.jpg', [DELTA])]
        pages[2]['para_blocks'][0]['blocks'][0]['lines_deleted'] = True
    elif change == 'part_not_merged_away':
        pages[2]['para_blocks'] = [table('p2.jpg', [DELTA])]
    elif change == 'part_without_parts':
        pages[2]['para_blocks'][0]['blocks'] = []
    elif change == 'no_marks':
        pages[2]['para_blocks'] = []
    elif change == 'page_missing':
        pages[2]['page_idx'] = 3
    elif change == 'text_before_the_part':
        pages[2]['para_blocks'].insert(0, words())
    elif change == 'no_part_at_that_place':
        pages[2]['preproc_blocks'][0]['bbox'] = LOWER
    elif change == 'two_parts_at_that_place':
        pages[2]['preproc_blocks'].append(table('x.jpg', [DELTA]))
    elif change == 'part_without_a_picture':
        pages[2]['preproc_blocks'] = [table('', [DELTA])]
    out = recovered(payload, source(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]))
    assert [item.get('source_page_end') for item in out] == [None, None, None]      # no range, every entry kept
    assert not any(key.startswith('_merged_table') or key == '_pdf_merged_table_sources' for item in out for key in item)


def test_text_is_compared_by_how_often_a_character_stands_in_it_not_only_by_which():
    # the row of page 3, whose mark is missing, is the row "Alpha" once more: no character the marked parts lack,
    # only more of them
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [ALPHA]], [HEAD, ALPHA, BRAVO, CHARLIE, ALPHA])
    payload['middle_json']['pdf_info'][2]['para_blocks'] = []
    assert ranges(payload) == [None, None, None]


def test_the_text_of_another_table_on_the_first_page_does_not_stand_in_for_a_missing_page():
    # the row of page 3, whose mark is missing, also stands in another table of page 1
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]], [HEAD, ALPHA, BRAVO, CHARLIE, DELTA])
    pages = payload['middle_json']['pdf_info']
    pages[0]['preproc_blocks'].insert(0, table('q.jpg', [DELTA], LOWER))
    pages[0]['para_blocks'].insert(0, table('q.jpg', [DELTA], LOWER))
    payload['content_list'].insert(0, {'type': 'table', 'page_idx': 0, 'bbox': [100, 500, 900, 800],
                                       'img_path': 'images/q.jpg', 'table_body': html([DELTA])})
    pages[2]['para_blocks'] = []
    assert ranges(payload) == [None, None, None, None]


def test_a_table_at_the_foot_with_a_mark_the_recogniser_does_not_write_settles_nothing():
    # page 3 was merged into the last block of page 2. That block is a table marked without being emptied: whether
    # it is another table that took those rows or what is left of a merge, such a record does not say
    payload = cut_row()
    items, pages = payload['content_list'], payload['middle_json']['pdf_info']
    foot = table('q.jpg', [DELTA], LOWER)
    foot['blocks'][0]['lines_deleted'] = True
    pages[1]['preproc_blocks'].append(table('q.jpg', [DELTA], LOWER))
    pages[1]['para_blocks'].append(foot)
    pages.append({'page_idx': 2, 'page_size': [300, 500], 'preproc_blocks': [table('p2.jpg', [['Echo', 'fifth reading']])],
                  'para_blocks': [gone()]})
    items += [{'type': 'table', 'page_idx': 1, 'bbox': [100, 500, 900, 800], 'img_path': 'images/q.jpg',
               'table_body': html([DELTA])},
              {'type': 'table', 'page_idx': 2, 'bbox': PLACE, 'img_path': '', 'table_caption': [], 'table_footnote': []}]
    assert ranges(payload) == [None, None, None, None]


def test_a_mark_in_part_on_the_next_page_is_not_read_as_the_end_of_the_table():
    # pages 1 and 2 are one table and its text is all there; whether the table of page 3 went into it, its mark does not say
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]], [HEAD, ALPHA, BRAVO, CHARLIE])
    third = table('p2.jpg', [DELTA])
    third['blocks'].append({'type': 'table_footnote', 'bbox': [30, 205, 270, 215], 'lines': [], 'lines_deleted': True})
    payload['middle_json']['pdf_info'][2]['para_blocks'] = [third]
    payload['content_list'][2].update(img_path='images/p2.jpg', table_body=html([DELTA]))
    assert ranges(payload) == [None, None, None]


def test_a_table_that_ends_before_a_table_of_the_next_page_has_its_range(tmp_path):
    # the same three pages; here the table of page 3 is another table, and its row is not in ours
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]], [HEAD, ALPHA, BRAVO, CHARLIE])
    items, pages = payload['content_list'], payload['middle_json']['pdf_info']
    pages[2]['para_blocks'] = [table('p2.jpg', [DELTA])]
    items[2].update(img_path='images/p2.jpg', table_body=html([DELTA]))
    out = recovered(payload, source(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]))
    assert [(item.get('source_page_end'), item['page_idx']) for item in out] == [(2, 0), (None, 2)]


def test_another_table_at_the_foot_of_a_page_ends_the_first_and_starts_its_own():
    # the second table stands under the merged part of the first; its own last row is cut by the next page break
    other = [['Item', 'Count'], ['bolt', '40 pieces,']]
    other_merged = [['Item', 'Count'], ['bolt', '40 pieces, in bags']]
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [['', 'in bags']]], [HEAD, ALPHA, BRAVO, CHARLIE])
    items, pages = payload['content_list'], payload['middle_json']['pdf_info']
    pages[1]['preproc_blocks'].append(table('q.jpg', other, LOWER))
    pages[1]['para_blocks'].append(table('q.jpg', other_merged, LOWER))             # page 3 went into this one
    items.insert(2, {'type': 'table', 'page_idx': 1, 'bbox': [100, 500, 900, 800], 'img_path': 'images/q.jpg',
                     'table_body': html(other_merged)})
    assert _merged_table_ends(payload) == {}                                        # comparing rows resolves neither
    found = [(item.get('source_page_end'), item.get('img_path')) for item in recover_pdf_items(items, payload)]
    assert found == [(2, 'images/p0.jpg'), (None, ''), (3, 'images/q.jpg'), (None, '')]


def test_a_merged_part_at_the_foot_of_a_page_is_no_table_that_took_the_next_page():
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]], [HEAD, ALPHA, BRAVO, CHARLIE])
    payload['middle_json']['pdf_info'][1]['para_blocks'].append(gone(LOWER))
    assert ranges(payload) == [None, None, None]


def test_rows_that_differ_without_any_merge_are_no_range():
    # one page, nothing merged: the table as merged and its part differ in the order of two rows
    payload = document([[HEAD, ALPHA, CHARLIE]], [HEAD, CHARLIE, ALPHA])
    assert [item.get('source_page_end') for item in recover_pdf_items(payload['content_list'], payload)] == [None]


def test_what_counts_as_merged_away():
    emptied = {'lines': [], 'lines_deleted': True}
    assert _merge_mark(gone()) is True
    assert _merge_mark({'type': 'table', 'blocks': [dict(emptied), dict(emptied)]}) is True
    # no mark at all
    assert _merge_mark(table('p.jpg', [HEAD])) is False
    assert _merge_mark({'type': 'table', 'blocks': []}) is False
    assert _merge_mark({'type': 'table', 'blocks': 7}) is False
    assert _merge_mark({'type': 'table'}) is False
    assert _merge_mark({'type': 'text', 'lines': [], 'lines_deleted': True}) is False
    assert _merge_mark({'type': 'text', 'blocks': [dict(emptied)]}) is False         # only a table is merged away
    assert _merge_mark('table') is False
    # marked in part, or marked and not emptied: nothing is read from it
    assert _merge_mark({'type': 'table', 'blocks': [dict(emptied), {'lines': []}]}) is None
    assert _merge_mark({'type': 'table', 'blocks': [dict(emptied), 'x']}) is None
    assert _merge_mark({'type': 'table', 'blocks': [{'lines': [{'spans': []}], 'lines_deleted': True}]}) is None


# ---------------------------------------------------------------- a part known from the marks goes with its table
class Unreadable:
    """A PDF whose text comes out as replacement characters."""
    rect = pymupdf.Rect(0, 0, 300, 500)

    def __enter__(self): return self
    def __exit__(self, *_): return False
    def __len__(self): return 3
    def __getitem__(self, _): return self
    def get_text(self, *_, **__): return {'blocks': [{'lines': [{'spans': [{'text': 'Char\ufffdie'}]}]}]}


@pytest.mark.parametrize('case', ['no_file', 'file_does_not_open', 'page_without_text', 'text_the_table_does_not_have',
                                  'page_out_of_the_file', 'the_source_agrees'])
def test_a_part_known_from_the_marks_goes_with_its_table_whatever_the_source_prints(case, tmp_path):
    # The empty entry of the part makes no block: left where it is, neither its place nor the text printed there
    # reaches a chunk. What the source prints at the place is compared later, with the finished table
    # (tests/test_table_continuation_text.py); here the fold does not ask the source at all.
    payload = cut_row()
    payload['content_list'][1]['table_footnote'] = ['Readings in kPa.']
    payload['content_list'][1]['_pdf_table_note_sources'] = [{'page': 2, 'bbox': [100, 405, 800, 430], 'text': 'Readings in kPa.'}]
    path = None
    if case == 'file_does_not_open':
        path = tmp_path / 'broken.pdf'
        path.write_bytes(b'not a pdf')
    elif case == 'page_without_text':
        path = source(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [])
    elif case == 'text_the_table_does_not_have':
        path = source(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE, DELTA])
    elif case == 'page_out_of_the_file':
        path = source(tmp_path, [HEAD, ALPHA, BRAVO_TOP])
    elif case == 'the_source_agrees':
        path = source(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE])
    with mock.patch('pymupdf.open', side_effect=AssertionError('the fold does not open the file for such a part')):
        out = recovered(payload, path)
    assert len(out) == 1 and out[0]['source_page_end'] == 2                  # the entry of page 2 is gone
    assert out[0]['table_footnote'] == ['Readings in kPa.']                  # its note goes with the table
    assert out[0]['_pdf_table_note_sources'][0]['text'] == 'Readings in kPa.'
    assert out[0]['_pdf_merged_table_sources'] == [{'page': 2, 'bbox': PLACE}]
    listed = out[0]['_pdf_marked_table_sources']                             # to be compared with the finished table
    assert [(region['page'], region['bbox']) for region in listed] == [(2, PLACE)]
    assert listed[0]['reading'] == {'rows': [['', 'aftertherestart'], ['Charlie', 'thirdreading']]}
    assert listed[0]['notes'] == []                                           # the part has no caption or note of its own
    assert not any(key.startswith('_merged_table') for item in out for key in item)


def test_what_the_recogniser_read_in_a_part():
    reading = _reading([html([['7', 'x'], ['７7', 'A'], ['', '-'], [' ✓ ', '']])])
    # NFKC: a wide 7 is a 7. White space is no part of a cell.
    assert reading == {'rows': [['7', 'x'], ['77', 'A'], ['', '-'], ['✓', '']]}
    # each listed region carries the reading of its own part, not of the whole table
    out = recovered(document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, ['7', 'x']]], [HEAD, ALPHA, BRAVO, ['7', 'x']]))
    assert out[0]['_pdf_marked_table_sources'][0]['reading'] == {'rows': [['', 'aftertherestart'], ['7', 'x']]}


def test_a_part_with_a_caption_of_its_own_lists_its_place():
    # The caption of a part says that the table goes on; its place is listed with the region, to be left out when
    # the part is compared with the source (table_repair._printed_spans).
    payload = cut_row()
    pages = payload['middle_json']['pdf_info']
    caption = {'type': 'table_caption', 'bbox': [30, 52, 270, 66], 'lines': [{'spans': [{'type': 'text', 'content': 'Table 3 (continued)'}]}]}
    pages[1]['preproc_blocks'][0]['blocks'].append(caption)
    pages[1]['para_blocks'][0]['blocks'].append({**caption, 'lines': [], 'lines_deleted': True})
    out = recovered(payload)
    assert out[0]['source_page_end'] == 2
    assert out[0]['_pdf_marked_table_sources'][0]['notes'] == [[100.0, 104.0, 900.0, 132.0]]


@pytest.mark.parametrize('size', [300, 'A4', [300], [300, '500'], {'w': 300, 'h': 500}])
def test_a_page_whose_size_is_not_two_numbers_gives_its_part_no_place(size):
    payload = cut_row()
    payload['middle_json']['pdf_info'][1]['page_size'] = size
    out = recovered(payload)                                     # no exception: the range stands, the place does not
    assert out[0]['source_page_end'] == 2 and not out[0].get('_pdf_marked_table_sources')


def test_a_part_without_an_entry_in_the_content_list_still_goes_with_its_table():
    payload = cut_row()
    del payload['content_list'][1]                               # the recogniser's result names no entry at the place
    out = recovered(payload)
    assert len(out) == 1 and out[0]['source_page_end'] == 2
    assert out[0]['_pdf_merged_table_sources'] == [{'page': 2, 'bbox': PLACE}]
    assert [region['page'] for region in out[0]['_pdf_marked_table_sources']] == [2]
    assert [part['page'] for part in out[0]['_pdf_merged_table_parts']] == [1, 2]    # for the text-layer check


@pytest.mark.parametrize('other', ['a table with a body', 'two empty entries'])
def test_a_place_that_is_not_one_empty_entry_stays_as_it_is(other):
    payload = cut_row()
    if other == 'a table with a body':                           # an entry of its own: it makes its own block
        payload['content_list'][1]['table_body'] = html([BRAVO_REST, CHARLIE])
    else:
        payload['content_list'].append(dict(payload['content_list'][1]))
    out = recovered(payload)
    assert len(out) == len(payload['content_list']) and out[0]['source_page_end'] == 2
    assert not any(key in ('_pdf_merged_table_sources', '_pdf_marked_table_sources') for item in out for key in item)


def test_the_parts_of_a_table_over_three_pages_are_listed_in_page_order():
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]], [HEAD, ALPHA, BRAVO, CHARLIE, DELTA])
    del payload['content_list'][1]                               # page 2 without an entry, page 3 with one
    out = recovered(payload)
    assert len(out) == 1
    assert [region['page'] for region in out[0]['_pdf_merged_table_sources']] == [2, 3]
    assert [region['page'] for region in out[0]['_pdf_marked_table_sources']] == [2, 3]


def test_the_source_confirms_the_part_and_its_note_moves_to_the_table(tmp_path):
    payload = cut_row()
    payload['content_list'][1]['table_footnote'] = ['Readings in kPa.']
    out = recovered(payload, source(tmp_path, [HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE]))
    assert len(out) == 1 and out[0]['table_footnote'] == ['Readings in kPa.']


# ---------------------------------------------------------------- what is left as it was
def plain():
    """Parts that are the merged rows one after the other, the repeated header dropped: what comparing rows resolves."""
    return document([[HEAD, ALPHA], [BRAVO], [HEAD, CHARLIE]], [HEAD, ALPHA, BRAVO, CHARLIE])


def test_a_table_the_row_comparison_resolves_is_not_looked_at_again(tmp_path):
    with_marks, without = plain(), document([[HEAD, ALPHA], [BRAVO], [HEAD, CHARLIE]], [HEAD, ALPHA, BRAVO, CHARLIE], marks=False)
    ends = _merged_table_ends(with_marks)
    assert ends == {(1, 'p0.jpg'): 3} and _marked_table_ends(with_marks, ends) == {}
    assert recovered(with_marks) == recovered(without)
    # and it is folded as before where the source says nothing: no file, a file that does not open, a scanned page
    broken = tmp_path / 'broken.pdf'
    broken.write_bytes(b'not a pdf')
    for path in (None, broken, source(tmp_path, [], [], [])):
        out = recovered(plain(), path)
        assert len(out) == 1 and out[0]['source_page_end'] == 3
        assert [r['page'] for r in out[0]['_pdf_merged_table_sources']] == [2, 3]
    with mock.patch('pymupdf.open', return_value=Unreadable()):
        assert len(recovered(plain(), tmp_path / 'any.pdf')) == 1


def test_the_row_comparison_still_writes_its_range_as_before_when_the_entry_has_another_body():
    # known and left alone: this path writes the last page before it compares the entry's body (the new path does not)
    payload = plain()
    payload['content_list'][0]['table_body'] = html([HEAD, ALPHA])
    assert ranges(payload) == [3, None, None]
    assert len(recovered(payload)) == 3


def test_a_part_the_row_comparison_gave_to_a_table_is_not_taken_by_another(tmp_path):
    # A: pages 1-3 by its rows. B, under A's part on page 2, would have the part of page 3 by the marks.
    a_merged = [HEAD, ALPHA, CHARLIE, DELTA]
    b_own, b_merged = [['Item', 'Count'], ['Delta', 'fourth']], [['Item', 'Count'], ['Delta', 'fourth reading']]

    def entry(page, image, rows, box=PLACE):
        return {'type': 'table', 'page_idx': page, 'bbox': box, 'img_path': f'images/{image}' if image else '',
                'table_caption': [], 'table_footnote': [], **({'table_body': html(rows)} if rows else {})}

    def page(number, parts, blocks):
        return {'page_idx': number, 'page_size': [300, 500], 'preproc_blocks': parts, 'para_blocks': blocks}

    payload = {'content_list': [entry(0, 'a.jpg', a_merged), entry(1, '', None),
                                entry(1, 'b.jpg', b_merged, [100, 500, 900, 800]), entry(2, '', None)],
               'middle_json': {'pdf_info': [
                   page(0, [table('a.jpg', [HEAD, ALPHA])], [table('a.jpg', a_merged)]),
                   page(1, [table('a1.jpg', [CHARLIE]), table('b.jpg', b_own, LOWER)], [gone(), table('b.jpg', b_merged, LOWER)]),
                   page(2, [table('f.jpg', [DELTA])], [gone()])]}}
    assert _merged_table_ends(payload) == {(1, 'a.jpg'): 3}
    assert ranges(payload) == [3, None, None, None]                              # B gets no range from that part
    without_marks = deepcopy(payload)
    for record in without_marks['middle_json']['pdf_info'][1:]:
        record['para_blocks'] = [block for block in record['para_blocks'] if block.get('blocks', [{}])[0].get('lines')]
    assert recovered(payload) == recovered(without_marks)                        # and A is folded as it was
    assert [r['page'] for r in recovered(payload)[0]['_pdf_merged_table_sources']] == [2, 3]


def test_a_claim_of_the_row_comparison_is_decided_without_the_claims_of_the_marks():
    region = {'page': 2, 'bbox': PLACE}
    by_rows = {'type': 'table', 'page_idx': 0, 'bbox': PLACE, 'img_path': 'images/a.jpg', 'table_body': html([HEAD, ALPHA]),
               '_merged_table_continuations': [dict(region)]}
    by_marks = {'type': 'table', 'page_idx': 0, 'bbox': [100, 500, 900, 800], 'img_path': 'images/b.jpg',
                'table_body': html([HEAD, CHARLIE]), '_merged_table_continuations': [dict(region)], '_merged_table_by_marks': True}
    part = {'type': 'table', 'page_idx': 1, 'bbox': PLACE, 'img_path': ''}
    out = merge_table_placeholders([by_rows, by_marks, part])
    assert len(out) == 2 and out[0]['_pdf_merged_table_sources'] == [region] and '_pdf_merged_table_sources' not in out[1]
    # two claims of one kind still leave the part alone, as before
    assert len(merge_table_placeholders([by_rows, dict(by_marks, _merged_table_by_marks=False), part])) == 3
    assert len(merge_table_placeholders([dict(by_rows, _merged_table_by_marks=True), by_marks, part])) == 3


def test_a_document_without_tables_or_without_the_page_record():
    assert recover_pdf_items([{'type': 'text', 'text': 'x', 'page_idx': 0}], {}) == [{'type': 'text', 'text': 'x', 'page_idx': 0}]
    payload = cut_row()
    assert ranges({'content_list': payload['content_list']}) == [None, None]
    assert _marked_table_ends({'middle_json': {'pdf_info': [{'page_idx': 0}, {'para_blocks': [gone()]}]}}, {}) == {}
