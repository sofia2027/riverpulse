"""Task 4: every long operation reports, without forcing a progress-bar dependency."""
import riverpulse
from riverpulse import progress as rp_progress


def test_reporter_calls_a_supplied_callable():
    seen = []
    r = rp_progress.report("x", total=3, progress=seen.append)
    r.update()
    r.update(2)
    r.done()
    assert seen and seen[-1] >= 1.0


def test_reporter_writes_to_stderr_by_default(capsys):
    rp_progress.report("downloading", total=2).update()
    assert "downloading" in capsys.readouterr().err


def test_reporter_without_a_total_still_works():
    seen = []
    r = rp_progress.report("x", progress=seen.append)
    r.update()
    r.done()
    assert seen[-1] == 1.0


def test_a_supplied_callable_suppresses_stderr(capsys):
    rp_progress.report("quiet", total=2, progress=lambda f: None).update()
    assert "quiet" not in capsys.readouterr().err


def test_the_reporter_works_as_a_context_manager(capsys):
    with rp_progress.report("ctx", total=1) as r:
        r.update()
    assert "ctx" in capsys.readouterr().err
