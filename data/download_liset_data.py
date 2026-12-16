"""
Download the Liset-lab training sessions from figshare ("cnn-ripple-data" project,
https://figshare.com/projects/cnn-ripple-data/117897, CC BY 4.0) into the layout expected by
``read_data.liset_lab_reader.Liset_Lab_Reader``:

    data/training_data/<article title>/
        <recording>.dat
        info.mat
        mapsCh.csv
        ripples.csv

The four sessions take ~2.5 GB in total. Files that already exist with the right size are skipped,
and every downloaded file is checked against its figshare MD5.

Usage
-----
    python data/download_liset_data.py                      # all sessions into data/training_data
    python data/download_liset_data.py --dest D:/my_data    # somewhere else
    python data/download_liset_data.py --list               # only show what would be downloaded
    python data/download_liset_data.py --sessions Dlx1 Thy7 # only sessions whose title contains these
    python data/download_liset_data.py --skip-dat           # metadata + annotations only (no .dat)

From Python:
    from data.download_liset_data import download_liset_data
    download_liset_data()
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request

FIGSHARE_API = "https://api.figshare.com/v2"
PROJECT_ID = 117897
DEFAULT_DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_data")
USER_AGENT = "ripples-snn-data-downloader"


def _get_json(url):
    """GET a figshare API endpoint and decode the JSON answer."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def list_sessions():
    """Return [{"title", "id", "files": [{"name", "size", "download_url", "computed_md5"}]}] for the project."""
    articles = _get_json(f"{FIGSHARE_API}/projects/{PROJECT_ID}/articles")
    sessions = []
    for article in articles:
        details = _get_json(f"{FIGSHARE_API}/articles/{article['id']}")
        sessions.append({"title": details["title"], "id": article["id"], "files": details["files"]})
    return sessions


def _md5(path, chunk=1 << 20):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url, out_path, size):
    """Stream ``url`` to ``out_path`` (through a .part file) with a simple progress line."""
    tmp_path = out_path + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    done = 0
    with urllib.request.urlopen(request, timeout=60) as response, open(tmp_path, "wb") as f:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            f.write(block)
            done += len(block)
            if size:
                print(f"\r    {done / 1e6:8.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    print()
    os.replace(tmp_path, out_path)


def download_liset_data(dest=DEFAULT_DEST, sessions=None, skip_dat=False, list_only=False):
    """
    Download the figshare sessions.

    Parameters
    ----------
    dest : str
        Destination folder (one subfolder per session is created). Default ``data/training_data``.
    sessions : list of str, optional
        Only download sessions whose title contains one of these strings.
    skip_dat : bool
        Skip the large .dat recordings (only metadata and annotations).
    list_only : bool
        Print what would be downloaded and return without downloading.

    Returns
    -------
    list of str: the session folders.
    """
    folders = []
    for session in list_sessions():
        title = session["title"]
        if sessions and not any(s.casefold() in title.casefold() for s in sessions):
            continue
        folder = os.path.join(dest, title)
        folders.append(folder)
        print(f"== {title}  (figshare article {session['id']})")

        for file in session["files"]:
            name, size = file["name"], file["size"]
            if skip_dat and name.endswith(".dat"):
                print(f"   skip {name} (--skip-dat)")
                continue
            out_path = os.path.join(folder, name)
            if list_only:
                print(f"   {name:55s} {size / 1e6:10.1f} MB")
                continue
            if os.path.exists(out_path) and os.path.getsize(out_path) == size:
                print(f"   ok   {name} (already downloaded)")
                continue

            os.makedirs(folder, exist_ok=True)
            print(f"   get  {name} ({size / 1e6:.1f} MB)")
            _download(file["download_url"], out_path, size)
            expected = file.get("computed_md5") or file.get("supplied_md5")
            if expected and _md5(out_path) != expected:
                os.remove(out_path)
                raise IOError(f"MD5 mismatch for {out_path}; the file was removed, please run again.")
    return folders


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download the Liset-lab cnn-ripple sessions from figshare.")
    parser.add_argument("--dest", default=DEFAULT_DEST, help=f"destination folder (default: {DEFAULT_DEST})")
    parser.add_argument("--sessions", nargs="*", help="only sessions whose title contains these strings")
    parser.add_argument("--skip-dat", action="store_true", help="do not download the .dat recordings")
    parser.add_argument("--list", action="store_true", help="only list the files")
    args = parser.parse_args(argv)
    download_liset_data(dest=args.dest, sessions=args.sessions, skip_dat=args.skip_dat, list_only=args.list)


if __name__ == "__main__":
    sys.exit(main())
