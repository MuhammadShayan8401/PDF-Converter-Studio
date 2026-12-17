import io
import json

from openpyxl import load_workbook

import reports


def test_idle_time_comparison(monkeypatch):
    table = {"columns": [{"name": "Machine", "type": "text"},
                         {"name": "Dashboard idle", "type": "duration"},
                         {"name": "Real idle", "type": "duration"}],
             "rows": [["=M1", "1:30", "2h 5m"]], "compare": [["Dashboard idle", "Real idle"]]}
    monkeypatch.setattr(reports.ai, "generate", lambda *a, **k: json.dumps(table))
    data = reports.make_report(None, "m", [("log.csv", b"=M1,1:30,2h 5m")], "compare idle time")
    ws = load_workbook(io.BytesIO(data)).active
    assert (ws["B2"].value, ws["C2"].value) == (90, 125)
    assert ws["A2"].data_type == "s"
    assert ws["D2"].value == '=IF(COUNT(B2,C2)=2,B2-C2,"")'
    assert ws["B3"].value == "=SUM(B2:B2)"
