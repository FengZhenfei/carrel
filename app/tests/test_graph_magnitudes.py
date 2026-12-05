"""C4: a value's magnitude suffix in a stated unit (8G in GB, 800M in GHz, 150M in M(USD)). Synthetic inputs."""
import math

import pytest

from kb_pipeline.graph.facts import classify_value


@pytest.mark.parametrize("value,unit,expected", [
    # a unit that states a magnitude of its own: the suffix is the value's own magnitude, taken into the unit's
    ("8G", "GB", 8), ("100M", "Mbps", 100), ("2T", "TB", 2), ("512Mi", "MiB", 512), ("5K", "KB", 5),
    ("800M", "GHz", 0.8), ("1.2G", "GHz", 1.2), ("500k", "MHz", 0.5),
    ("8Gi", "GB", 8 * 2**30 / 1e9), ("8G", "GiB", 8e9 / 2**30),                     # binary and decimal, each exact
    ("150M", "M(USD)", 150), ("150M", "M（美元）", 150), ("150M", "MUSD", 150), ("150M", "M USD", 150),
    ("3B", "M(USD)", 3000), ("5k", "k元", 5),
    # elsewhere the suffix scales the number as before
    ("2G", "Hz", 2e9), ("2G", "B", 2e9), ("5M", "MAU", 5e6), ("1.5T", "Tokens", 1.5e12), ("3B", "USD", 3e9),
    ("50k", "km", 5e4), ("5M", "km", 5e6), ("10K", "kg", 1e4), ("1.2M", "kHz", 1.2e6),   # k units: thousand, million
    ("8G", "G", 8), ("10t", "吨", 10),
    ("10T", "吨", 10), ("5T", "tons", 5), ("10T", "公吨", 10),                       # T before tons is the ton
    ("1.2G", "GHZ", 1.2), ("1.2G", "Ghz", 1.2), ("800M", "MHZ", 800),               # the spelling facts are grouped by
])
def test_a_magnitude_suffix_in_a_stated_unit(value, unit, expected):
    got = classify_value(value, unit=unit)
    assert got["kind"] == "scalar" and math.isclose(got["num"], expected, rel_tol=1e-12), got


@pytest.mark.parametrize("value,unit", [
    ("3B", "B/s"), ("3B", "Bytes/s"), ("3B", "GB"),          # B: three billion, or three bytes
])
def test_a_suffix_that_may_be_the_unit_itself_is_no_number(value, unit):
    got = classify_value(value, unit=unit)
    assert got["num"] is None and got["kind"] == "text", got


def test_a_column_keeps_one_measure():
    """Only correcting a suffix that repeats the unit's prefix turned a rising GHz column (800M, 1.2G) into a falling
    one, and 1000M and 1G in Mbps stopped being equal (the review of batch 1, third version)."""
    ghz = [classify_value(v, unit="GHz")["num"] for v in ("800M", "1.2G", "2", "2.4G")]
    assert ghz == sorted(ghz) and ghz[0] == pytest.approx(0.8)
    assert classify_value("1000M", unit="Mbps")["num"] == classify_value("1G", unit="Mbps")["num"] == 1000
    gb = classify_value("500M-2G", unit="GB")
    assert (gb["kind"], gb["lo"], gb["hi"]) == ("range", pytest.approx(0.5), pytest.approx(2.0))


def test_the_same_reading_written_two_ways_is_no_conflict():
    from kb_pipeline.graph.reconcile import _values_equal

    a = {"value": "8G", "unit": "GB", "value_num": 8.0}
    b = {"value": "8", "unit": "GB", "value_num": 8.0}
    assert _values_equal(a, b)
    c = {"value": "16", "unit": "GB", "value_num": 16.0}
    assert not _values_equal(a, c)


def test_tons_and_dollars_are_spelt_one_way():
    from kb_pipeline.measure_units import canonical_unit
    # the metric tonne in its names; ton(s) alone may be a short or long ton and keeps its own spelling (Codex's review)
    assert [canonical_unit(u) for u in ("吨", "公吨", "tonne", "tonnes", "美元", "T", "t")] == ["t", "t", "t", "t", "USD", "T", "t"]
    assert canonical_unit("tons") != "t" and canonical_unit("ton") != "t"
    from kb_pipeline.graph.facts import classify_value
    assert classify_value("10T", unit="tons")["num"] == classify_value("10T", unit="吨")["num"] == 10


def test_a_cached_fact_gets_its_numbers_from_its_strings():
    """A fact cached by the code before C4 kept value_num 8e9 for "8G" in GB; read back, its numbers are derived again
    from its strings, so the payload and the comparison agree (Codex's review)."""
    from kb_pipeline.graph.facts import comparable_number, refresh_numbers
    cached = {"subject": "x", "property": "memory", "value": "8G", "unit": "GB", "unit_canonical": "GB",
              "value_num": 8e9, "min_num": None, "typ_num": None, "max_num": None, "kinds": {"value": "scalar"}}
    refresh_numbers(cached)
    assert cached["value_num"] == comparable_number(cached) == 8
    assert cached["subject"] == "x" and cached["value"] == "8G"
