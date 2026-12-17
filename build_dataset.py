"""Optional command-line helper: clean the CSV and save the results to data/.

    python build_dataset.py                       # uses data/source_inventory.csv
    python build_dataset.py path/to/other.csv
"""
import sys
from pathlib import Path

from cleaning import clean_inventory, load_raw_csv
from estimation import estimate_inventory, flatten_for_export

DATA = Path(__file__).parent / "data"
src = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "source_inventory.csv"
if not src.exists():
    sys.exit(f"CSV not found: {src}")

raw = load_raw_csv(src)
clean, log = clean_inventory(raw)
inv = estimate_inventory(clean)
flatten_for_export(inv).to_csv(DATA / "cleaned_inventory.csv", index=False)
log.to_csv(DATA / "cleaning_log.csv", index=False)
print(f"{len(raw)} source rows -> {len(inv)} unique properties; {len(log)} log entries")
print(log["check"].value_counts().to_string() if len(log) else "No issues found")
print(f"Saved to {DATA}/cleaned_inventory.csv and cleaning_log.csv")
