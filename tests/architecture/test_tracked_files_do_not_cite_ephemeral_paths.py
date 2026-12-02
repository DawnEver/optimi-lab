"""optimi_lab's tracked evidence points at persistent inputs, not machine-local output."""

from pathlib import Path

from dev_lab.dev.famtests import ephemeralrefs, evidencerefs

_ROOT = Path(__file__).resolve().parents[2]


def test_tracked_files_cite_persistent_evidence() -> None:
    ephemeralrefs.assert_no_tracked_file_cites_ephemeral(root=_ROOT, floor=250, headroom=30)


def test_the_scanner_still_convicts(tmp_path: Path) -> None:
    ephemeralrefs.assert_the_scanner_still_convicts(tmp_path)


def test_tracked_values_do_not_record_output_as_evidence() -> None:
    evidencerefs.assert_no_tracked_value_cites_output_evidence(root=_ROOT, floor=300, headroom=30)


def test_the_evidence_scanner_still_convicts(tmp_path: Path) -> None:
    evidencerefs.assert_the_evidence_scan_still_convicts(tmp_path)
