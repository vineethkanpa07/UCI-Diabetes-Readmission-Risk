"""Download the UCI "Diabetes 130-US Hospitals" dataset into data/raw/.

Run from the repo root:
    python scripts/download_data.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
RAW_DIR = Path("data/raw")
FILES = ["diabetic_data.csv", "IDs_mapping.csv"]


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if all((RAW_DIR / name).exists() for name in FILES):
        print(f"Data already in {RAW_DIR}, skipping download")
        return

    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    # the csv files may be inside a subfolder in the zip, so match by name
    for member in archive.namelist():
        name = Path(member).name
        if name in FILES:
            (RAW_DIR / name).write_bytes(archive.read(member))
            print(f"Saved {RAW_DIR / name}")

    missing = [name for name in FILES if not (RAW_DIR / name).exists()]
    if missing:
        print(f"Could not find {missing} in the zip")
        sys.exit(1)


if __name__ == "__main__":
    main()
