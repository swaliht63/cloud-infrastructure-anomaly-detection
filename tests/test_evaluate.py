import json

from src.evaluate import main


def test_evaluation_reports_validation_and_reserves_test(capsys):
    main()

    output = capsys.readouterr().out
    report = json.loads(output)

    assert report["validation"]["persistence"]["mae"] >= 0
    assert report["validation"]["persistence"]["rmse"] >= 0
    assert report["test_rows_reserved"] > 0
    assert "reserved for final evaluation" in report["note"]

