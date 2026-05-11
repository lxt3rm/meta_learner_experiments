from pathlib import Path

data_dir = Path("all_csvs")
output_file = Path("dataset_names.txt")

csv_files = sorted(p.name for p in data_dir.glob("*.csv"))

with output_file.open("w", encoding="utf-8") as f:
    for name in csv_files:
        f.write(f"{name}\n")

print(f"Wrote {len(csv_files)} filenames to {output_file}")