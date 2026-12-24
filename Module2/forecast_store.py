"""Location of the forecast shared by the demand pipeline and its consumers."""
from pathlib import Path

FORECAST_FILE = Path(__file__).resolve().parent / "data" / "forecasted_cargos.json"
