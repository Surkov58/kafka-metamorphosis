"""Download bird recordings from xeno-canto (API v3).

For each species the script asks the API for good recordings
(quality A or B), skips recordings with other birds in the
background and saves up to MAX_PER_SPECIES files to data/raw/<species>/.
It also writes data/raw/metadata.csv with the author and licence
of every file, because the licences require us to name the authors.

The API key is read from the .env file (XENO_CANTO_API_KEY=...).
"""

import csv
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

API_URL = "https://xeno-canto.org/api/3/recordings"
USER_AGENT = "kafka-metamorphosis/0.1 (university project)"

# Folder name -> search query (scientific name).
# q:">C" means quality A or B.
SPECIES = {
    "kavka": 'gen:Coloeus sp:monedula q:">C"',
    "havran": 'gen:Corvus sp:frugilegus q:">C"',
    "vrana": 'gen:Corvus sp:corone q:">C"',
    "straka": 'gen:Pica sp:pica q:">C"',
    "sojka": 'gen:Garrulus sp:glandarius q:">C"',
}

MAX_PER_SPECIES = 80      # how many recordings we keep per species
MAX_LENGTH_S = 120        # skip very long recordings (seconds)
PAUSE_S = 1.0             # pause between downloads, be nice to the server

DATA_DIR = Path("data/raw")
METADATA_FILE = DATA_DIR / "metadata.csv"


def length_to_seconds(text):
    """Convert '1:23' or '1:02:03' to seconds."""
    seconds = 0
    for part in text.split(":"):
        seconds = seconds * 60 + int(part)
    return seconds


def search(query, api_key):
    """Return the list of recordings for one query (first page only)."""
    params = {"query": query, "key": api_key, "per_page": 500}
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(API_URL, params=params, headers=headers, timeout=60)
    response.raise_for_status()
    data = response.json()
    print(f"  found {data['numRecordings']} recordings")
    return data["recordings"]


def is_usable(rec):
    """Keep only short recordings without other birds in the background."""
    if rec.get("also") and any(name.strip() for name in rec["also"]):
        return False
    try:
        if length_to_seconds(rec["length"]) > MAX_LENGTH_S:
            return False
    except ValueError:
        return False
    return True


def download_file(url, target):
    """Download one file. Skip it if it is already on disk."""
    if target.exists():
        return False
    if url.startswith("//"):
        url = "https:" + url
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(url, headers=headers, timeout=120)
    response.raise_for_status()
    target.write_bytes(response.content)
    return True


def main():
    load_dotenv()
    api_key = os.getenv("XENO_CANTO_API_KEY")
    if not api_key:
        print("Missing XENO_CANTO_API_KEY in the .env file.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for species, query in SPECIES.items():
        print(f"{species}: {query}")
        folder = DATA_DIR / species
        folder.mkdir(exist_ok=True)

        recordings = [rec for rec in search(query, api_key) if is_usable(rec)]
        # Oldest first: new uploads on xeno-canto do not change our data set.
        recordings.sort(key=lambda rec: int(rec["id"]))
        recordings = recordings[:MAX_PER_SPECIES]
        print(f"  using {len(recordings)} recordings")

        for rec in recordings:
            target = folder / f"XC{rec['id']}.mp3"
            try:
                if download_file(rec["file"], target):
                    time.sleep(PAUSE_S)
            except requests.RequestException as error:
                print(f"  XC{rec['id']} failed: {error}")
                continue
            rows.append({
                "file": f"{species}/{target.name}",
                "species": species,
                "id": rec["id"],
                "recordist": rec.get("rec", ""),
                "licence": rec.get("lic", ""),
                "quality": rec.get("q", ""),
                "length": rec.get("length", ""),
                "type": rec.get("type", ""),
                "url": rec.get("url", ""),
            })
        print(f"  done, files in {folder}")

    if not rows:
        print("No recordings were downloaded.")
        return

    with open(METADATA_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {METADATA_FILE}")


if __name__ == "__main__":
    main()