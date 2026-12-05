"""A table the recogniser merged across pages stands on its first page with the rows of all its pages. Its review
picture and the cells read from the PDF show the first page only. When such a table went to review, an answer that
agreed with the first page was put in place of the whole table, and the rows of the other pages were deleted; where
the page break cut a row in two, the half from the next page was taken out of the row. Neither needs a wrong answer:
the model reads the picture faithfully.

Such a table is now known by what it holds beyond the part that was read at its own place, and a review of that
place does not rewrite it. The first tests fail on the code before the change; the others pin what is left as it
was."""
import json
from copy import deepcopy
from unittest import mock

import pymupdf
import pytest

from kb_pipeline.chunking.chunker import blocks_to_chunks
from kb_pipeline.chunking.diagnose import chunk_diagnostics
from kb_pipeline.models import ParsedBlock
from kb_pipeline.parsers import table_repair
from kb_pipeline.parsers.common import grid_to_markdown
from kb_pipeline.parsers.mineru_pdf import mineru_pdf_blocks
from kb_pipeline.parsers.mineru_quality import tables_beyond_their_parts
from kb_pipeline.parsers.pdf_enhanced import parse_pdf_enhanced

BOX = [30, 50, 270, 200]            # where the table stands on a 300 x 500 page
PLACE = [100, 100, 900, 400]        # BOX in thousandths of the page, as the content list gives it

HEAD = ['Name', 'Meaning']
ALPHA, LOST = ['Alpha', 'first reading'], ['Alpha', '']              # the recogniser lost a cell of the first page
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
    return {'type': 'table', 'bbox': box, 'blocks': [{'type': 'table_body', 'bbox': box, 'lines': [], 'lines_deleted': True}]}


def words(text='3 What the readings mean', box=(30, 420, 270, 440)):
    return {'type': 'text', 'bbox': list(box), 'lines': [{'spans': [{'type': 'text', 'content': text}]}]}


def document(parts, merged, text_after=()):
    """One table over len(parts) pages: the parts as they were read, the delivered table on the first page."""
    items, pages = [], []
    for i, rows in enumerate(parts):
        items.append({'type': 'table', 'page_idx': i, 'bbox': PLACE, 'img_path': 'images/p0.jpg' if i == 0 else '',
                      'table_caption': [], 'table_footnote': [], **({'table_body': html(merged)} if i == 0 else {})})
        pages.append({'page_idx': i, 'page_size': [300, 500], 'preproc_blocks': [table(f'p{i}.jpg', rows)],
                      'para_blocks': ([table('p0.jpg', merged)] if i == 0 else [gone()]) + ([words()] if i in text_after else [])})
    return {'content_list': items, 'middle_json': {'pdf_info': pages}}


def draw(page, rows, box=BOX):
    """Rows with ruled cells, so that the page has cells of its own for a table to be reviewed against."""
    height = (box[3] - box[1]) / 3
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            x0, x1 = (box[0], 110) if c == 0 else (110, box[2])
            page.draw_rect(pymupdf.Rect(x0, box[1] + r * height, x1, box[1] + (r + 1) * height), color=(0, 0, 0), width=0.7)
            if cell:
                page.insert_text((x0 + 4, box[1] + r * height + 14), cell, fontsize=8)


def ruled(tmp_path, *pages):
    """One part of the table on each page."""
    doc = pymupdf.open()
    for rows in pages:
        draw(doc.new_page(width=300, height=500), rows)
    path = tmp_path / 'ruled.pdf'
    doc.save(path)
    doc.close()
    return path


def routed(tmp_path, payload, path, answer):
    """The whole PDF route. The review model answers with the rows given, or with what a function makes of the request."""
    answer = {'side_effect': answer} if callable(answer) else {'return_value': {'rows': [list(row) for row in answer]}}
    with mock.patch('kb_pipeline.parsers.mineru_pdf.call_mineru_sync', return_value=deepcopy(payload)), \
            mock.patch.object(table_repair, 'transcribe_table', **answer) as asked:
        blocks = parse_pdf_enhanced(mineru_url='unused', vlm_base_url='http://unused', vlm_api_key='', vlm_model_id='m',
                                    vlm_concurrency=1, path=path, cache_dir=tmp_path)
    return blocks, asked.call_count


def reviewed(tmp_path, payload, path, answer):
    """The route for a document of one table; the model answers with what the picture of the first page shows."""
    blocks, asked = routed(tmp_path, payload, path, answer)
    tables = [block for block in blocks if block.block_type == 'table']
    assert len(tables) == 1
    return tables[0], '\n'.join(block.text for block in blocks), asked


def grid(block):
    return [line for line in block.text.splitlines() if line.startswith('|') and not set(line) <= set('|- ')]


FIRST_PAGE = [HEAD, ALPHA, BRAVO_TOP]                # what the first page prints, and what its picture shows


# ---------------------------------------------------------------- what the change adds
def test_a_review_of_the_first_page_does_not_delete_the_rows_of_the_other_pages(tmp_path):
    # Three pages. A line of text after the part of page 2 leaves the last page of the table unknown.
    payload = document([[HEAD, LOST, BRAVO_TOP], [BRAVO_REST, CHARLIE], [DELTA]], [HEAD, LOST, BRAVO, CHARLIE, DELTA],
                       text_after=[1])
    path = ruled(tmp_path, FIRST_PAGE, [BRAVO_REST, CHARLIE], [DELTA])
    block, text, asked = reviewed(tmp_path, payload, path, FIRST_PAGE)
    assert block.metadata.get('page_end') is None                           # the range is not what protects it
    assert all(word in block.text for word in ('Charlie', 'third reading', 'Delta', 'fourth reading', 'after the restart'))
    assert asked == 0
    # not asked, and the status says that: no answer was checked and found wanting
    assert block.metadata['table_review'] == {'status': 'unverified', 'model': 'm', 'reason': 'beyond_review_image'}
    # what the first page prints and the table lacks is kept as source text, as for any table that is not verified
    lines = block.text.splitlines()
    assert lines[lines.index('SOURCE TEXT (cell alignment unverified):') + 1:] == ['Alpha first reading']
    assert 'table_beyond_own_part' not in block.metadata


@pytest.mark.parametrize('text_after', [[], [1]])       # with the last page known from the marks, and without
def test_a_review_of_the_first_page_does_not_cut_a_row_that_goes_on_over_the_break(text_after, tmp_path):
    # The break cuts the last row and nothing else follows: as many rows as the first page has, and more text.
    payload = document([[HEAD, LOST, BRAVO_TOP], [BRAVO_REST]], [HEAD, LOST, BRAVO], text_after=text_after)
    block, text, asked = reviewed(tmp_path, payload, ruled(tmp_path, FIRST_PAGE, [BRAVO_REST]), FIRST_PAGE)
    assert 'second reading, taken after the restart' in block.text
    assert asked == 0 and block.metadata['table_review']['status'] == 'unverified'
    assert 'first reading' in block.text and 'table_beyond_own_part' not in block.metadata


def test_a_whole_table_whose_only_question_is_its_legend_keeps_the_rows_of_the_other_pages(tmp_path):
    # Nothing of the table is missing. Its note is a legend, and a legend alone sends a table to review: before the
    # change the answer about the first page was accepted and put in place of the whole table.
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE]], [HEAD, ALPHA, BRAVO, CHARLIE], text_after=[1])
    payload['content_list'][0]['table_footnote'] = ['Legend: * means estimated']
    block, text, asked = reviewed(tmp_path, payload, ruled(tmp_path, FIRST_PAGE, [BRAVO_REST, CHARLIE]), FIRST_PAGE)
    assert grid(block) == ['| Name | Meaning |', '| Alpha | first reading |',
                           '| Bravo | second reading, taken after the restart |', '| Charlie | third reading |']
    assert asked == 0 and block.metadata['table_review']['reason'] == 'beyond_review_image'
    assert 'Legend: * means estimated' in block.text and 'SOURCE TEXT' not in block.text


A_TOP, A_REST = [HEAD, ['Ann', 'one'], ['Bob', 'two']], [['Cid', 'three'], ['Dan', 'four']]
B_WHOLE = [HEAD, ['Eve', 'five'], ['Fay', 'six']]
C_TOP, C_REST = [HEAD, ['Gus', 'seven'], ['Hal', 'eight, first']], [['', 'half'], ['Ian', 'nine']]
UPPER, MIDDLE, LOWER = [30, 50, 270, 170], [30, 200, 270, 320], [30, 340, 270, 460]
NOTE_NAME, NOTE_VALUE = [30, 465, 100, 477], [110, 465, 270, 477]


def test_each_table_of_a_document_is_judged_at_its_own_place(tmp_path):
    # Page 1: table A, merged with its part on page 2, and a form row that is attached to it as its note.
    # Page 2: what is left of A's part, table B on this page alone, a line of text.
    # Page 3: table C, merged with its part on page 4; the break cuts a row, so its last page is not found from rows.
    # Each of the three lost a cell of its first page. Entries leave the list while notes are attached and emptied
    # parts are folded: the tables are told apart in the list as it is afterwards, and every one of them is looked at.
    lost = lambda rows: [rows[0], [rows[1][0], '']] + rows[2:]
    a, c = lost(A_TOP) + A_REST, [HEAD, ['Gus', ''], ['Hal', 'eight, first half'], ['Ian', 'nine']]
    place = lambda box: [v / (300, 500)[i % 2] * 1000 for i, v in enumerate(box)]
    entry = lambda page, box, image='', rows=None: {
        'type': 'table', 'page_idx': page, 'bbox': place(box), 'img_path': f'images/{image}' if image else '',
        'table_caption': [], 'table_footnote': [], **({'table_body': html(rows)} if rows else {})}
    line = lambda page, box, value: {'type': 'text', 'text': value, 'page_idx': page, 'bbox': place(box)}
    closing = words('Some closing words on this page.', (30, 470, 270, 485))
    note = [words('Status:', NOTE_NAME), words('approved', NOTE_VALUE)]
    payload = {'content_list': [
        line(0, [30, 20, 270, 40], 'An opening paragraph of the document.'),
        entry(0, LOWER, 'a.jpg', a), line(0, NOTE_NAME, 'Status:'), line(0, NOTE_VALUE, 'approved'),
        entry(1, UPPER), entry(1, MIDDLE, 'b.jpg', lost(B_WHOLE)), line(1, [30, 470, 270, 485], 'Some closing words on this page.'),
        entry(2, LOWER, 'c.jpg', c),
        entry(3, UPPER),
    ], 'middle_json': {'pdf_info': [
        {'page_idx': 0, 'page_size': [300, 500], 'preproc_blocks': [table('a.jpg', lost(A_TOP), LOWER)] + note,
         'para_blocks': [table('a.jpg', a, LOWER)] + note},
        {'page_idx': 1, 'page_size': [300, 500],
         'preproc_blocks': [table('a2.jpg', A_REST, UPPER), table('b.jpg', lost(B_WHOLE), MIDDLE), closing],
         'para_blocks': [gone(UPPER), table('b.jpg', lost(B_WHOLE), MIDDLE), closing]},
        {'page_idx': 2, 'page_size': [300, 500], 'preproc_blocks': [table('c.jpg', lost(C_TOP), LOWER)],
         'para_blocks': [table('c.jpg', c, LOWER)]},
        {'page_idx': 3, 'page_size': [300, 500], 'preproc_blocks': [table('c2.jpg', C_REST, UPPER)], 'para_blocks': [gone(UPPER)]},
    ]}}
    doc = pymupdf.open()
    for tables, lines in (([(A_TOP, LOWER)], [((30, 474), 'Status:'), ((110, 474), 'approved')]),
                          ([(A_REST + [['', '']], UPPER), (B_WHOLE, MIDDLE)], [((30, 480), 'Some closing words on this page.')]),
                          ([(C_TOP, LOWER)], []),
                          ([(C_REST + [['', '']], UPPER)], [])):
        page = doc.new_page(width=300, height=500)
        for rows, box in tables:
            draw(page, rows, box)
        for point, value in lines:
            page.insert_text(point, value, fontsize=8)
    path = tmp_path / 'three.pdf'
    doc.save(path)
    doc.close()

    def what_the_picture_shows(image, **request):
        printed = json.loads(request['prompt'].split('\n')[-1])['text']
        return {'rows': B_WHOLE if 'Eve' in printed else C_TOP if 'Gus' in printed else A_TOP}

    with mock.patch('kb_pipeline.parsers.mineru_pdf.call_mineru_sync', return_value=deepcopy(payload)):
        raw = [block for block in mineru_pdf_blocks(mineru_url='unused', path=path, cache_dir=tmp_path) if block.block_type == 'table']
    assert ['Status: approved' in block.text for block in raw] == [True, False, False]          # the note went to A
    assert [bool(block.metadata.get('table_beyond_own_part')) for block in raw] == [True, False, True]
    blocks, asked = routed(tmp_path, payload, path, what_the_picture_shows)
    first, second, third = [block for block in blocks if block.block_type == 'table']
    assert asked == 1                                                                           # table B alone
    assert second.metadata['table_review']['status'] == 'accepted' and '| Eve | five |' in second.text
    assert len(grid(first)) == 5 and '| Dan | four |' in first.text
    assert grid(third) == ['| Name | Meaning |', '| Gus |  |', '| Hal | eight, first half |', '| Ian | nine |']
    assert [block.metadata['table_review']['reason'] for block in (first, third)] == ['beyond_review_image'] * 2
    assert not any('table_beyond_own_part' in block.metadata for block in blocks)


def marked(tmp_path, rows, **metadata):
    image = tmp_path / 'table.png'
    image.write_bytes(b'a picture the model is never shown')
    text = grid_to_markdown(rows)
    return ParsedBlock(parser='fixture', parser_profile='fixture', doc_type='pdf', block_type='table', block_id='table',
                       text=text, table_markdown=text,
                       metadata={'table_review_reasons': ['native_text_missing'], 'table_review_image': str(image),
                                 'table_beyond_own_part': True, **metadata})


@pytest.mark.parametrize('rows,metadata,answer,asked,reason', [
    ([HEAD, LOST, BRAVO], {}, [], 0, 'beyond_review_image'),                                  # would have been asked
    ([HEAD, LOST, BRAVO], {'table_review_image': 'no such picture'}, [], 0, 'missing_image'),      # would not: as before
    ([HEAD, ['', 'x'], ['', 'x']], {}, [], 0, 'ambiguous_row_keys'),                               # would not: as before
    # not such a table: asked, and the reason is what became of the answer
    ([HEAD, LOST, BRAVO], {'table_beyond_own_part': False}, [], 1, 'no_model_answer'),
    ([HEAD, LOST, BRAVO], {'table_beyond_own_part': False}, [['x', 'y', 'z']], 1, 'verification_incomplete'),
])
def test_the_status_gives_the_reason_a_table_was_not_asked_about(rows, metadata, answer, asked, reason, tmp_path):
    block = marked(tmp_path, rows, **metadata)
    with mock.patch.object(table_repair, 'transcribe_table', return_value={'rows': answer}) as model:
        stats = table_repair.review_pdf_tables([block], base_url='fixture', api_key='', model_id='m', cache_dir=tmp_path)
    assert model.call_count == asked and stats == {'requested': asked, 'accepted': 0, 'unverified': 1}
    assert block.metadata['table_review'] == {'status': 'unverified', 'model': 'm', 'reason': reason}
    assert 'table_beyond_own_part' not in block.metadata


def test_the_console_note_for_a_table_that_was_not_asked_about_does_not_speak_of_an_answer(tmp_path):
    payload = document([[HEAD, LOST, BRAVO_TOP], [BRAVO_REST, CHARLIE]], [HEAD, LOST, BRAVO, CHARLIE], text_after=[1])
    blocks, asked = routed(tmp_path, payload, ruled(tmp_path, FIRST_PAGE, [BRAVO_REST, CHARLIE]), FIRST_PAGE)
    chunks = blocks_to_chunks(kb_id='kb', file_key=1, content_version='v', parser_profile='p', blocks=blocks,
                              max_tokens=400, overlap_tokens=40)
    notes = {note['key']: note['params'] for note in chunk_diagnostics(chunks, max_tokens=400, blocks=blocks)['reasons']
             if note['key'].startswith('table_')}
    assert asked == 0 and notes == {'table_source_alignment': [1]}        # "source text retained", nothing about a review


# ---------------------------------------------------------------- what is left as it was
def test_a_table_on_one_page_is_still_corrected_by_its_review(tmp_path):
    whole = [HEAD, ALPHA, BRAVO]
    payload = document([[HEAD, LOST, BRAVO]], [HEAD, LOST, BRAVO])
    block, text, asked = reviewed(tmp_path, payload, ruled(tmp_path, whole), whole)
    assert asked == 1
    assert block.metadata['table_review']['status'] == 'accepted'
    assert '| Alpha | first reading |' in block.text and 'SOURCE TEXT' not in block.text


def test_formula_delimiters_the_delivered_table_adds_do_not_keep_it_from_review(tmp_path):
    part, delivered = [HEAD, LOST, ['Bravo', '<eq>x^2 + 1</eq>']], [HEAD, LOST, ['Bravo', ' $x^2 + 1$ ']]
    payload = document([part], delivered)
    block, text, asked = reviewed(tmp_path, payload, ruled(tmp_path, [HEAD, ALPHA, ['Bravo', 'x^2 + 1']]), [HEAD, ALPHA, ['Bravo', 'x^2 + 1']])
    assert asked == 1 and 'table_beyond_own_part' not in block.metadata


def test_the_sign_of_an_amount_on_the_next_page_keeps_the_table_from_review(tmp_path):
    # The next page prints a "$" alone, and the recogniser joins it to the last cell of the first page. That is no
    # formula delimiter: the picture of the first page does not show it, and an answer about that page would take it
    # out of the table.
    first, part = [HEAD, ALPHA, ['Price', '100']], [HEAD, LOST, ['Price', '100']]
    payload = document([part, [['', '$']]], [HEAD, LOST, ['Price', '100$']])
    block, text, asked = reviewed(tmp_path, payload, ruled(tmp_path, first, [['', '$']]), first)
    assert asked == 0 and block.metadata['table_review']['reason'] == 'beyond_review_image'
    assert '| Price | 100$ |' in block.text


def test_the_mark_is_removed_from_a_table_that_needs_no_review(tmp_path):
    payload = document([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST, CHARLIE]], [HEAD, ALPHA, BRAVO, CHARLIE])
    path = ruled(tmp_path, FIRST_PAGE, [BRAVO_REST, CHARLIE])
    with mock.patch('kb_pipeline.parsers.mineru_pdf.call_mineru_sync', return_value=deepcopy(payload)):
        blocks = mineru_pdf_blocks(mineru_url='unused', path=path, cache_dir=tmp_path)
    assert blocks[0].metadata['table_beyond_own_part'] is True
    assert 'table_beyond_own_part' not in blocks[0].metadata['source_item']
    block, text, asked = reviewed(tmp_path, payload, path, FIRST_PAGE)
    assert asked == 0 and 'table_review' not in block.metadata and 'table_beyond_own_part' not in block.metadata
    assert 'SOURCE TEXT' not in block.text


@pytest.mark.parametrize('parts,delivered,beyond', [
    ([[HEAD, ALPHA], [CHARLIE]], [HEAD, ALPHA, CHARLIE], True),                      # rows of another page
    ([[HEAD, ALPHA, BRAVO_TOP], [BRAVO_REST]], [HEAD, ALPHA, BRAVO], True),          # a row that goes on over the break
    ([[HEAD, ALPHA], [['', '✓'], ['', '—']]], [HEAD, ALPHA, ['', '✓'], ['', '—']], True),   # rows without a letter
    ([[HEAD, ALPHA], [['', ''], ['', '']]], [HEAD, ALPHA, ['', ''], ['', '']], True),       # empty rows of another page
    # a row that goes on over the break with signs alone
    ([[HEAD, ['Alpha', 'first (see note']], [['', ')*']]], [HEAD, ['Alpha', 'first (see note)*']], True),
    ([[HEAD, ['Alpha', '12']], [['', '± ✓']]], [HEAD, ['Alpha', '12 ± ✓']], True),
    ([[HEAD, ALPHA]], [HEAD, ALPHA], False),                                         # the table of its own picture
    # a formula as it was read and as it is delivered, with the delimiters the recogniser has by default or is set to
    ([[HEAD, ['Alpha', '<eq>x^2</eq>']]], [HEAD, ['Alpha', ' $x^2$ ']], False),
    ([[HEAD, ['Alpha', '<eq>x^2</eq> and <eq>y &lt; 1</eq>']]], [HEAD, ['Alpha', ' \\(x^2\\)  and  \\(y < 1\\) ']], False),
    ([[HEAD, ['Alpha', '<eq>x&lt;y</eq>']]], [HEAD, ['Alpha', ' $x<y$ ']], False),   # unescaped, as it writes it
    ([[HEAD, ['Alpha', 'a b']]], [HEAD, ['Alpha', 'a  b']], False),                  # white space only
    # the sign of an amount: as it was read, it is the table of its picture; added from the next page, it is not
    ([[HEAD, ['Price', '$100']]], [HEAD, ['Price', '$100']], False),
    ([[HEAD, ['Price', '100']], [['', '$']]], [HEAD, ['Price', '100$']], True),
    ([[HEAD, ['Price', '100']], [['', '\\)']]], [HEAD, ['Price', '100\\)']], True),
    ([[HEAD, ['Price', '<eq>x</eq> 100']], [['', '$']]], [HEAD, ['Price', ' $x$  100$']], True),  # a formula as well
    ([[HEAD, ['Price', '<eq>x</eq> 100']]], [HEAD, ['Price', '$x$ 100']], False),
    ([[HEAD, ['Price', '<eq>x</eq> 100']]], [HEAD, ['Price', '$x 100$']], True),     # not where the formula stands
    ([[HEAD, ALPHA]], [HEAD, ['Alpha', 'first reading 2']], True),                   # another digit in a cell
    ([[HEAD, ['Alpha', 'first-reading']]], [HEAD, ['Alpha', 'first–reading']], True),     # another sign in a cell
    ([[HEAD, ALPHA]], [HEAD, ['ALPHA', 'first reading']], True),                     # another letter in a cell
    ([[HEAD, ALPHA, CHARLIE]], [HEAD, ALPHA], True),                                 # not the table of its picture
])
def test_which_tables_are_not_what_was_read_in_their_own_picture(parts, delivered, beyond):
    payload = document(parts, delivered)
    assert tables_beyond_their_parts(payload['content_list'], payload) == ({0} if beyond else set())


def test_the_body_and_the_page_record_are_read_in_the_forms_they_come_in():
    payload = document([[HEAD, ALPHA], [CHARLIE]], [HEAD, ALPHA, CHARLIE])
    item = payload['content_list'][0]
    under_html = {**{key: value for key, value in item.items() if key != 'table_body'}, 'html': item['table_body']}
    assert tables_beyond_their_parts([under_html], payload) == {0}
    assert tables_beyond_their_parts([item], {'middle_json': json.dumps(payload['middle_json'])}) == {0}


def test_a_table_whose_part_cannot_be_named_is_not_judged():
    merged = [HEAD, ALPHA, CHARLIE]
    payload = document([[HEAD, ALPHA], [CHARLIE]], merged)
    items = payload['content_list']
    assert tables_beyond_their_parts(items, {}) == set()                             # no page record
    assert tables_beyond_their_parts(items, {'middle_json': {'pdf_info': []}}) == set()
    twice = deepcopy(payload)
    twice['middle_json']['pdf_info'][0]['preproc_blocks'].append(table('p0.jpg', [HEAD, ALPHA]))
    assert tables_beyond_their_parts(items, twice) == set()                          # two parts with its picture
    for change in ({'img_path': ''}, {'table_body': None}, {'table_body': 7}, {'type': 'text'}, {'page_idx': 5}):
        assert tables_beyond_their_parts([{**items[0], **change}], payload) == set()
    other = deepcopy(payload)
    other['middle_json']['pdf_info'][0]['preproc_blocks'] = [table('q.jpg', [HEAD, ALPHA])]
    assert tables_beyond_their_parts(items, other) == set()                          # no part with its picture
    nameless = deepcopy(payload)
    nameless['middle_json']['pdf_info'][0]['preproc_blocks'] = [table('', [HEAD, ALPHA])]
    assert tables_beyond_their_parts([{**items[0], 'img_path': ''}], nameless) == set()      # no name names no part
