"""Verify the version 3 forecast handoff through the optimizer CLI."""
import json
from datetime import date
from pathlib import Path

import httpx

from Module2 import demand_pipeline_version3 as pipeline
from Module2 import forecast_store
from Module3 import run_module3 as cli


def test_clean_start_consumes_fresh_forecast(tmp_path, monkeypatch):
    assert forecast_store.FORECAST_FILE == Path(pipeline.__file__).parent / "data" / "forecasted_cargos.json"
    export = tmp_path / "Module2" / "data" / "forecasted_cargos.json"
    monkeypatch.setattr(forecast_store, "FORECAST_FILE", export)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "DB_MODULE_AVAILABLE", False)

    # A stale file relative to the launch directory must never be used or overwritten.
    stale = tmp_path / "data" / export.name
    stale.parent.mkdir()
    stale.write_text("[]", encoding="utf-8")
    assert not export.exists()

    def offline(request):
        raise httpx.ConnectError("Offline test", request=request)

    client = httpx.Client(transport=httpx.MockTransport(offline))
    monkeypatch.setattr(cli.httpx, "Client", lambda **kwargs: client)
    generated = []
    generate = pipeline.generate_module2_cargos

    def generate_once(**kwargs):
        assert not generated
        generated.extend(generate(**kwargs))
        # The solver must read the published file even if the generator returns nothing.

    monkeypatch.setattr(pipeline, "generate_module2_cargos", generate_once)
    consumed = []
    solver = cli.FreightHeuristicSolverImproved

    def capture_solver(**kwargs):
        consumed.extend(kwargs["cargos"])
        return solver(**kwargs)

    monkeypatch.setattr(cli, "FreightHeuristicSolverImproved", capture_solver)
    threads = pipeline.torch.get_num_threads()
    try:
        pipeline.torch.set_num_threads(1)
        cli.main()
    finally:
        pipeline.torch.set_num_threads(threads)

    published = json.loads(export.read_text(encoding="utf-8"))
    assert len(published) == len(generated) == 4 * 14
    assert stale.read_text(encoding="utf-8") == "[]"
    assert len(consumed) == 30
    first_day = min(date.fromisoformat(row["due_date"]) for row in published)
    for actual, row, fresh in zip(consumed, published, generated):
        for key in ("id", "origin", "destination", "commodity", "weight", "priority"):
            assert actual[key] == row[key] == fresh[key]
        assert row["due_date"] == fresh["due_date"].strftime("%Y-%m-%d")
        days = (date.fromisoformat(row["due_date"]) - first_day).days
        assert actual["due_date_offset_hrs"] == max(24, 24 * days)
    assert cli.fetch_actual_cargos_from_module2()[:30] == consumed
