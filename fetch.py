"""Download the seven data files for a new experiment, checking each digest."""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def check(path, record):
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Unexpected content in {path}. Check the data version and sources.json.")

def main():
    data = Path("data")
    data.mkdir(exist_ok=True)
    for name, record in json.loads(Path("sources.json").read_text()).items():
        dest = data / name
        if dest.is_file():
            check(dest, record)
        else:
            with tempfile.TemporaryDirectory(dir=data) as tmp:
                partial = Path(tmp) / name
                subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                                "--retry", "3", "--output", str(partial), record["url"]], check=True)
                check(partial, record)
                partial.replace(dest)
        print(f"Verified {name} ({record['bytes']:,} bytes)", flush=True)

if __name__ == "__main__":
    main()
