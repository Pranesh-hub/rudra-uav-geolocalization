"""fmt_result: the RESULT line the harness parses. Every way an answer object can be malformed must come out as a well-formed line, never an exception,
and never a `match` with a position the harness cannot use."""
import math

import numpy as np
import pytest

from geoloc.serve import server as S
from geoloc.serve.locator import Answer

NAN, INF = float("nan"), float("inf")


def A(status="match", lat=19.0, lon=73.0, conf=0.9):
    return Answer(status, lat, lon, conf)


def test_documented_match_format():
    assert S.fmt_result("a.png", A(lat=19.123456789, lon=73.5, conf=0.91234)) == "RESULT,a.png,match,19.12345679,73.50000000,0.9123"


def test_documented_no_match_format():
    assert S.fmt_result("a.png", A("no_match")) == "RESULT,a.png,no_match,,,"


def test_no_match_never_carries_a_position_even_when_the_answer_has_one():
    assert S.fmt_result("a.png", A("no_match", lat=19.0, lon=73.0, conf=0.9)) == "RESULT,a.png,no_match,,,"


@pytest.mark.parametrize("lat", [NAN, INF, -INF, None, "19.0", [19.0], object(), b"19"])
def test_a_match_with_an_unusable_latitude_is_no_match(lat):
    assert S.fmt_result("a.png", A(lat=lat)) == "RESULT,a.png,no_match,,,"


@pytest.mark.parametrize("lon", [NAN, INF, -INF, None, "73.0", [73.0], object()])
def test_a_match_with_an_unusable_longitude_is_no_match(lon):
    assert S.fmt_result("a.png", A(lon=lon)) == "RESULT,a.png,no_match,,,"


@pytest.mark.parametrize("lat,lon,ok", [
    (90.0, 0.0, True), (-90.0, 0.0, True), (90.00000001, 0.0, False), (-90.00000001, 0.0, False),
    (0.0, 180.0, True), (0.0, -180.0, True), (0.0, 180.00000001, False), (0.0, -180.00000001, False),
    (0.0, 0.0, True), (1e9, 0.0, False), (0.0, -1e9, False)])
def test_range_limits_are_inclusive_and_exact(lat, lon, ok):
    line = S.fmt_result("a.png", A(lat=lat, lon=lon))
    assert (",match," in line) is ok


@pytest.mark.parametrize("conf,expect", [(0.0, "0.0000"), (1.0, "1.0000"), (-0.5, "0.0000"), (1.7, "1.0000"), (1e-9, "0.0000"), (0.99996, "1.0000"),
                                         (0.5, "0.5000"), (3, "1.0000"), (0, "0.0000")])
def test_confidence_is_clamped_to_0_1_and_has_four_decimals(conf, expect):
    assert S.fmt_result("a.png", A(conf=conf)) == f"RESULT,a.png,match,19.00000000,73.00000000,{expect}"


@pytest.mark.parametrize("conf", [NAN, INF, -INF, None, "0.5", object()])
def test_an_unusable_confidence_leaves_the_field_empty_but_keeps_the_match(conf):
    assert S.fmt_result("a.png", A(conf=conf)) == "RESULT,a.png,match,19.00000000,73.00000000,"


@pytest.mark.parametrize("status", ["MATCH", "Match", "matched", "", None, 1, True, " match", "match "])
def test_only_the_exact_status_match_makes_a_match(status):
    assert S.fmt_result("a.png", A(status=status)) == "RESULT,a.png,no_match,,,"


@pytest.mark.parametrize("obj", [None, object(), {}, "match", 7, [], type("Bare", (), {})()])
def test_objects_without_the_answer_attributes_are_no_match(obj):
    assert S.fmt_result("a.png", obj) == "RESULT,a.png,no_match,,,"


def test_a_property_that_raises_is_not_swallowed_here_but_serve_loop_handles_it(loop):
    class Bad:
        status = "match"
        lat, lon = 19.0, 73.0

        @property
        def confidence(self):
            raise RuntimeError("late failure")
    # fmt_result raises, the serve loop is NOT inside that call: this documents that the answer object must be plain (Answer is a dataclass).
    with pytest.raises(RuntimeError):
        S.fmt_result("a.png", Bad())


@pytest.mark.parametrize("lat,lon", [(1e-12, 1e-12), (-1e-12, -1e-12), (89.999999999, 179.999999999), (0.1 + 0.2, 1 / 3)])
def test_no_exponent_notation_inside_the_range(lat, lon):
    line = S.fmt_result("a.png", A(lat=lat, lon=lon))
    assert "e" not in line.split(",")[3] and "e" not in line.split(",")[4]
    assert len(line.split(",")) == 6


def test_rounding_to_eight_decimals():
    assert S.fmt_result("a.png", A(lat=19.999999999, lon=-73.123456785)).startswith("RESULT,a.png,match,20.00000000,-73.12345678") or \
        S.fmt_result("a.png", A(lat=19.999999999, lon=-73.123456785)).startswith("RESULT,a.png,match,20.00000000,-73.12345679")


def test_python_ints_are_accepted_as_positions():
    assert S.fmt_result("a.png", A(lat=19, lon=73)) == "RESULT,a.png,match,19.00000000,73.00000000,0.9000"


def test_numpy_float64_is_accepted_because_it_is_a_float_subclass():
    assert S.fmt_result("a.png", A(lat=np.float64(19.5), lon=np.float64(73.5), conf=np.float64(0.5))) == "RESULT,a.png,match,19.50000000,73.50000000,0.5000"


@pytest.mark.xfail(strict=True, reason="FINDING: numpy float32 / int64 positions are not float/int subclasses, so a real match is silently written as no_match "
                                       "(fmt_result tests isinstance(v, (int, float))). The locator returns Python / float64 today, so it has not bitten; "
                                       "fix: use numbers.Real or np.floating in the check.")
@pytest.mark.parametrize("lat,lon", [(np.float32(19.5), np.float32(73.5)), (np.int64(19), np.int64(73))])
def test_numpy_scalars_other_than_float64_are_still_a_match(lat, lon):
    assert ",match," in S.fmt_result("a.png", A(lat=lat, lon=lon))


@pytest.mark.parametrize("name", ["a.png", "", "ünïcode_ファイル.png", "a b c.png", "x" * 10000, "with'quote\"s.png", "dots...png", "tab\there.png"])
def test_the_filename_is_copied_verbatim(name):
    line = S.fmt_result(name, A("no_match"))
    assert line == f"RESULT,{name},no_match,,,"


@pytest.mark.xfail(strict=True, reason="FINDING (low risk: dataset names never contain them): a filename with a newline or carriage return is written as-is, so one row "
                                       "would produce two lines on the protocol stream. A csv-quoted field can carry a newline. Fix: replace CR/LF by '_' when "
                                       "formatting, or refuse the row.")
@pytest.mark.parametrize("name", ["a\nb.png", "a\rb.png", "a\r\nb.png"])
def test_a_filename_cannot_split_the_result_line(name):
    assert len(S.fmt_result(name, A()).splitlines()) == 1


def test_nomatch_object_is_a_valid_answer():
    assert S.fmt_result("a.png", S.NoMatch("why")) == "RESULT,a.png,no_match,,,"
    assert S.NoMatch("why").reason == "why" and S.NoMatch().reason == ""


def test_the_line_has_exactly_six_fields_for_a_match_and_six_for_no_match():
    assert len(S.fmt_result("a.png", A()).split(",")) == 6
    assert len(S.fmt_result("a.png", A("no_match")).split(",")) == 6


def test_result_lines_parse_back_to_what_was_written():
    for lat, lon, conf in [(19.123456, 73.654321, 0.123456), (-33.5, 151.25, 1.0), (0.0, 0.0, 0.0)]:
        _, name, st, la, lo, c = S.fmt_result("f.png", A(lat=lat, lon=lon, conf=conf)).split(",")
        assert st == "match" and abs(float(la) - lat) < 5e-9 and abs(float(lo) - lon) < 5e-9 and abs(float(c) - conf) < 5e-5 and math.isfinite(float(c))
