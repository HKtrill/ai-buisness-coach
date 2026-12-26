"""The committed Commit 6 records, checked in any clone. These tests exist only once the authoritative run has written the
records: without them there is nothing to check, and a skip would look like a missing verification."""
from selective_cascade.completion import exits, record, report

REPLAY, FINAL, MATRIX = (record.read(name) for name in (record.REPLAY, record.FINAL, record.EXIT))

if MATRIX is not None:
    def test_the_records_bind_each_other_and_the_accepted_commit5_record():
        assert len(record.existing()) == 1
        assert FINAL["sources"]["replay"] == REPLAY["content_sha256"] and record.commit5()["content_sha256"] == record.COMMIT5[1]
        assert MATRIX["sources"] == dict(final_validation=FINAL["content_sha256"], replay=REPLAY["content_sha256"],
                                         commit5=record.COMMIT5[1])

    def test_the_exit_matrix_follows_from_the_evidence_it_holds():
        from corrected_cascade.execution import jsonable
        again = jsonable(exits.matrix(record.exit_evidence(MATRIX["evidence_of_the_run"])))
        assert {k: MATRIX[k] for k in again} == again and MATRIX["pr48_closes"] and not MATRIX["phase2_complete"]

    def test_the_report_is_the_one_the_records_give():
        text = report.DOCUMENT.read_text(encoding="utf-8")
        assert text == report.render(record.commit5(), REPLAY, FINAL, MATRIX)
