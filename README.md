# data/

Put the SpendOptix CSV here as **`source_inventory.csv`** (columns: `property_name, type, cpm_inr, monthly_users`).
The app loads it automatically. You can also upload a CSV from the sidebar instead.

This folder also receives the cleaned dataset when you run `python build_dataset.py`:

* `cleaned_inventory.csv` - one row per unique property: original values, values used, every derived field with status / method / confidence
* `cleaning_log.csv` - every duplicate merge, missing/suspicious value, CPM outlier and exclusion

No original data is shipped with the app and none was invented.
