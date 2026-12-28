import pytest

from sme_forecast.files import replacing


def test_two_writers_do_not_disturb_each_other(tmp_path):
    target = tmp_path / "result.txt"
    with replacing(target) as slow:
        slow.write_text("slow")
        with replacing(target) as fast:
            fast.write_text("fast")
        assert target.read_text() == "fast"
    assert target.read_text() == "slow"


def test_old_file_survives_a_failed_write(tmp_path):
    target = tmp_path / "result.txt"
    target.write_text("old")
    with pytest.raises(RuntimeError), replacing(target) as tmp:
        tmp.write_text("half")
        raise RuntimeError
    assert target.read_text() == "old"
    assert list(tmp_path.iterdir()) == [target]
