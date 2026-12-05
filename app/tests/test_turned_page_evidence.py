"""The text of a table's or a picture's own place on a page stored turned (pdf_evidence.add_pdf_region_evidence).

A page stored with /Rotate is shown upright, and the recogniser gives its places in the frame of the page as shown.
PyMuPDF's get_text reads, and clips, in the frame of the page as stored. The text of a place was read through its
coordinates all the same, and so from another rectangle of the page: a paragraph standing elsewhere was kept with the
table as source text, or given to the picture model as text printed in the picture, text elsewhere was taken for the
legend of a table, and what the place does print was not seen.

No text is read by coordinates on such a page now, as the picture restoration (pdf_images) and the layout signals
(mineru_pdf) leave such pages alone. What needs no coordinates is kept: a footnote, a legend in it, and the review
picture, which get_pixmap crops in the frame as shown. Upright pages are read as before. The cases of a turned page
fail on the code before the change."""
from unittest import mock

import pymupdf
import pytest

from kb_pipeline.models import ParsedBlock
from kb_pipeline.parsers import table_repair
from kb_pipeline.parsers.pdf_evidence import add_pdf_region_evidence

PLACE = [100, 100, 900, 400]                    # in thousandths of the page as shown: 30-270 x 50-200 points
ROWS = [['Name', 'Value'], ['Alpha', '12'], ['Charlie', '30']]
TABLE = '| Name | Value |\n| --- | --- |\n| Alpha | 12 |\n| Charlie | 30 |'
LACKED = ['ValveLimit', '']                     # a field printed inside the place that the table lacks
PARAGRAPH = (110, 232, 'Paragraph after the table.')        # under the place, its own block
FOOTNOTE = 'Source: site survey.'
# words all over the page as shown, outside the place
FILLER = [(x, y, 'Filler') for x in range(10, 290, 60) for y in range(20, 500, 30) if not 40 <= y <= 215]


def turned(tmp_path, *pages):
    """Pages of (turn, items), each showing 300 x 500 with (x, y, text) as the page shows them. A page turned by
    90 or 270 degrees (True: 90) is stored 500 x 300, one turned by 180 degrees 300 x 500, with /Rotate."""
    doc = pymupdf.open()
    for turn, items in pages:
        turn = 90 if turn is True else int(turn)
        page = doc.new_page(width=500, height=300) if turn in (90, 270) else doc.new_page(width=300, height=500)
        page.set_rotation(turn)
        for x, y, text in items:
            page.insert_text(pymupdf.Point(x, y) * page.derotation_matrix, text, fontsize=8, rotate=page.rotation)
    path = tmp_path / 'source.pdf'
    doc.save(path)
    doc.close()
    return path


def cells(rows, top=80):
    return [(40 + 100 * c, top + 20 * r, cell) for r, row in enumerate(rows) for c, cell in enumerate(row) if cell]


def table(page=1, **metadata):
    return ParsedBlock('mineru', 'p', 'pdf', 'table', TABLE, f't{page}', page_idx=page, bbox=list(PLACE),
                       table_markdown=TABLE, metadata=metadata)


def picture():
    return ParsedBlock('mineru', 'p', 'pdf', 'image', '', 'i', page_idx=1, bbox=list(PLACE), visual_ref='i.png',
                       metadata={'source_footnote': FOOTNOTE})


def kept(block, tmp_path):
    """What the table keeps as source text after a review that got no answer."""
    with mock.patch.object(table_repair, 'transcribe_table', return_value={}):
        table_repair.review_pdf_tables([block], base_url='http://unused', api_key='', model_id='m', cache_dir=tmp_path)
    lines = block.text.splitlines()
    label = next((i for i, line in enumerate(lines) if line.startswith('SOURCE TEXT')), None)
    return lines[label + 1:] if label is not None else None


# ---------------------------------------------------------------- what the change adds
@pytest.mark.parametrize('turn', [True, False])
def test_a_table_on_a_turned_page_keeps_no_text_read_elsewhere(turn, tmp_path):
    path = turned(tmp_path, (turn, cells([*ROWS, LACKED]) + [PARAGRAPH]))
    block = table()
    add_pdf_region_evidence([block], path, tmp_path)
    assert block.metadata.get('table_missing_spans') == (None if turn else ['ValveLimit'])
    assert kept(block, tmp_path) == (None if turn else ['ValveLimit'])


@pytest.mark.parametrize('turn', [True, False])
def test_a_picture_on_a_turned_page_is_given_its_footnote_and_no_text_read_elsewhere(turn, tmp_path):
    path = turned(tmp_path, (turn, [(40, 80, 'Pump'), PARAGRAPH]))
    block = picture()
    add_pdf_region_evidence([block], path, tmp_path)
    assert block.metadata['visual_source_context'] == (FOOTNOTE if turn else 'Pump\n' + FOOTNOTE)


@pytest.mark.parametrize('turn', [90, 180, 270, 0])
def test_no_text_is_read_by_place_on_a_page_turned_any_way(turn, tmp_path):
    path = turned(tmp_path, (turn, [(40, 80, 'Pump')] + FILLER))
    block = picture()
    add_pdf_region_evidence([block], path, tmp_path)
    assert block.metadata['visual_source_context'] == (FOOTNOTE if turn else 'Pump\n' + FOOTNOTE)


@pytest.mark.parametrize('turn', [True, False])
def test_text_elsewhere_on_a_turned_page_is_not_taken_for_the_legend_of_a_table(turn, tmp_path):
    # The legend of something else, at the top of the page: not under the table, upright or turned.
    path = turned(tmp_path, (turn, cells(ROWS) + [(40, 40, 'Legend: N = no')]))
    block = table()
    add_pdf_region_evidence([block], path, tmp_path)
    assert block.metadata.get('table_source_legend') is None


def test_each_page_is_taken_as_it_is_stored(tmp_path):
    path = turned(tmp_path, (True, cells([*ROWS, LACKED]) + [PARAGRAPH]), (False, cells([*ROWS, LACKED]) + [PARAGRAPH]),
                  (True, cells([*ROWS, LACKED]) + [PARAGRAPH]))
    blocks = [table(page) for page in (1, 2, 3)]
    add_pdf_region_evidence(blocks, path, tmp_path)
    assert [block.metadata.get('table_missing_spans') for block in blocks] == [None, ['ValveLimit'], None]


# ---------------------------------------------------------------- what needs no coordinates
def test_a_legend_in_the_footnote_still_sends_a_table_on_a_turned_page_to_review(tmp_path):
    pictures = {}
    for turn in (True, False):
        path = turned(tmp_path, (turn, cells(ROWS)))
        block = table(source_footnote='"Y" means yes')
        add_pdf_region_evidence([block], path, tmp_path)
        assert block.metadata['table_review_reasons'] == ['symbol_legend']
        assert bool(block.metadata['table_source_text']) is not turn      # read on the upright page only
        shown = pymupdf.Pixmap(block.metadata['table_review_image'])
        pictures[turn] = (shown.width, shown.height, sum(1 for v in shown.samples[::shown.n] if v < 128))
    assert pictures[True] == pictures[False] and pictures[True][2] > 0     # the place as shown, turned or not
