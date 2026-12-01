"""Download CORAAL-QA and the CORAAL components it covers into data/datasets/.

    uv run python scripts/download_coraal.py                 # all five components
    uv run python scripts/download_coraal.py --components LES VLD   # smaller first try

Writes ``coraal_qa/`` (the questions, cloned from GitHub) and
``coraal/<COMPONENT>/`` (audio and time-aligned transcripts, latest release per
component, from lingtools.uoregon.edu). CORAAL is CC BY-NC-SA 4.0. Root:
``$LSR_DATA`` (default ``data/datasets``). Re-running skips what is present.
"""

from __future__ import annotations

import argparse
import http.client
import os
import re
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

BASE = "https://lingtools.uoregon.edu/coraal"
QA_REPO = "https://github.com/christinachance/CORAAL-QA.git"
COMPONENTS = ["DCB", "LES", "PRV", "ROC", "VLD"]  # the ones CORAAL-QA labels


def listing(url: str) -> list[str]:
    html = urllib.request.urlopen(url).read().decode("utf-8", "replace")
    return re.findall(r'href="([^"?/][^"]*)"', html)


def fetch(url: str, dest: Path, tries: int = 8) -> None:
    """Download to ``dest``, resuming a dropped connection with HTTP Range requests.

    lingtools.uoregon.edu closes long transfers now and then (a 904 MB archive
    stopped at 376 MB), so a short read is retried from where it stopped, not
    raised. The file is complete only when its size matches Content-Length.
    """
    part = dest.with_name(dest.name + ".part")
    total = None
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have and resp.status != 206:  # server ignored Range: start over
                    have = 0
                length = int(resp.headers.get("Content-Length", 0))
                total = have + length if length else total
                with open(part, "ab" if have else "wb") as f:
                    while chunk := resp.read(1 << 20):
                        f.write(chunk)
        except (OSError, http.client.HTTPException) as e:  # URLError, timeouts, resets
            print(f"  attempt {attempt}: {type(e).__name__}: {e}", flush=True)
        size = part.stat().st_size if part.exists() else 0
        if total and size >= total:
            part.rename(dest)
            return
        print(f"  {size / 1e6:.0f} of {(total or 0) / 1e6:.0f} MB, resuming", flush=True)
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"{url}: incomplete after {tries} attempts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--components", nargs="+", default=COMPONENTS, choices=COMPONENTS)
    args = parser.parse_args()
    root = Path(os.environ.get("LSR_DATA", "data/datasets"))

    qa = root / "coraal_qa"
    if not qa.exists():
        subprocess.run(["git", "clone", "--depth", "1", QA_REPO, str(qa)], check=True)

    for comp in args.components:
        dest = root / "coraal" / comp
        dest.mkdir(parents=True, exist_ok=True)
        versions = sorted(v for v in listing(f"{BASE}/{comp.lower()}/") if v[:2] == "20")
        url = f"{BASE}/{comp.lower()}/{versions[-1]}"
        wanted = re.compile(r"_(audio_part\d+|textfiles)_.*\.tar\.gz$")
        files = [f for f in listing(url) if wanted.search(f)]
        for name in files:
            marker = dest / f".{name}.done"
            if marker.exists():
                continue
            print(f"{comp}: {name}", flush=True)
            archive = dest / name
            fetch(url + name, archive)
            with tarfile.open(archive) as tar:
                tar.extractall(dest, filter="data")
            archive.unlink()
            marker.touch()
    print(f"done: {root / 'coraal'}")


if __name__ == "__main__":
    main()
