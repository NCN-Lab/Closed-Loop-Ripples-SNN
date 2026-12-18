"""
Download the Zenodo SWR dataset (https://doi.org/10.5281/zenodo.25284226, CC BY 4.0) into the layout
expected by ``read_data.zenodo_reader.Zenodo_Reader``:

    data/Zenodo_SWR_dataset/
        README.md
        sessions.csv
        signal_chain_cl_experiments.xml
        <session>/
            settings.xml, structure.oebin, continuous.dat, channel_map.csv
            events/events_selected_manually.txt, events/events_SNN.txt

Zenodo serves the dataset as one zip (~2.1 GB, ~2.7 GB unpacked). It is checked against its Zenodo
MD5, unpacked, and deleted afterwards (keep it with --keep-zip). If the destination already holds
the dataset, nothing is downloaded. Dropped connections are retried, and an interrupted download
resumes where it stopped (also when the script is run again).

Usage
-----
    python data/download_zenodo_data.py                      # into data/Zenodo_SWR_dataset
    python data/download_zenodo_data.py --dest D:/my_data    # somewhere else
    python data/download_zenodo_data.py --list               # only show what would be downloaded
    python data/download_zenodo_data.py --keep-zip           # keep the zip after unpacking

From Python:
    from data.download_zenodo_data import download_zenodo_data
    download_zenodo_data()
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile

ZENODO_API = "https://zenodo.org/api/records"
RECORD_ID = 25284226
DOI = "10.5281/zenodo.25284226"
DEFAULT_DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Zenodo_SWR_dataset")
USER_AGENT = "ripples-snn-data-downloader"
RETRIES = 6


def _retry(func, *args, attempts=RETRIES):
    """Call ``func`` again (after 5, 10, 20 ... s) when the connection fails; Zenodo sometimes resets it."""
    for attempt in range(1, attempts + 1):
        try:
            return func(*args)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
            if attempt == attempts:
                raise
            wait = 5 * 2 ** (attempt - 1)
            print(f"\n   connection problem ({error}); retrying in {wait} s ({attempt}/{attempts - 1})")
            time.sleep(wait)


def _get_json(url):
    """GET a Zenodo API endpoint and decode the JSON answer."""
    def get():
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    return _retry(get)


def list_files():
    """Return [{"name", "size", "md5", "url"}] for the files of the Zenodo record."""
    record = _get_json(f"{ZENODO_API}/{RECORD_ID}")
    files = []
    for file in record["files"]:
        checksum = file.get("checksum", "")
        files.append({"name": file["key"], "size": file["size"],
                      "md5": checksum.split(":", 1)[1] if checksum.startswith("md5:") else None,
                      "url": file["links"]["self"]})
    return files


def _md5(path, chunk=1 << 20):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url, out_path, size):
    """
    Stream ``url`` to ``out_path`` (through a .part file) with a simple progress line.
    An interrupted download is resumed from the .part file (HTTP Range) instead of restarting.
    """
    tmp_path = out_path + ".part"

    def get():
        done = os.path.getsize(tmp_path) if os.path.exists(tmp_path) else 0
        if size and done >= size:
            return
        headers = {"User-Agent": USER_AGENT}
        if done:
            headers["Range"] = f"bytes={done}-"
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            if done and response.status != 206:      # server ignored the range: start over
                done = 0
            with open(tmp_path, "ab" if done else "wb") as f:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
                    done += len(block)
                    if size:
                        print(f"\r    {done / 1e6:8.1f} / {size / 1e6:.1f} MB", end="", flush=True)
        if size and done < size:
            raise ConnectionError(f"download stopped at {done} of {size} bytes")

    _retry(get)
    print()
    os.replace(tmp_path, out_path)


def _dataset_root(folder):
    """The folder (``folder`` or one below it) that contains sessions.csv, or None."""
    for root, _, files in os.walk(folder):
        if "sessions.csv" in files:
            return root
    return None


def download_zenodo_data(dest=DEFAULT_DEST, keep_zip=False, list_only=False):
    """
    Download and unpack the Zenodo SWR dataset.

    Parameters
    ----------
    dest : str
        Destination folder; it ends up containing sessions.csv and one subfolder per session.
        Default ``data/Zenodo_SWR_dataset``.
    keep_zip : bool
        Keep the downloaded zip next to the dataset instead of deleting it after unpacking.
    list_only : bool
        Print what would be downloaded and return without downloading.

    Returns
    -------
    str: the dataset folder (``dest``).
    """
    files = list_files()
    print(f"== Zenodo record {RECORD_ID} (doi:{DOI})")
    for file in files:
        print(f"   {file['name']:45s} {file['size'] / 1e6:10.1f} MB")
    if list_only:
        return dest

    if os.path.exists(os.path.join(dest, "sessions.csv")):
        print(f"   ok   dataset already in {dest} (delete sessions.csv there to download again)")
        return dest

    os.makedirs(dest, exist_ok=True)
    for file in files:
        out_path = os.path.join(dest, file["name"])
        if os.path.exists(out_path) and os.path.getsize(out_path) == file["size"]:
            print(f"   ok   {file['name']} (already downloaded)")
        else:
            print(f"   get  {file['name']} ({file['size'] / 1e6:.1f} MB)")
            _download(file["url"], out_path, file["size"])
        if file["md5"] and _md5(out_path) != file["md5"]:
            os.remove(out_path)
            raise IOError(f"MD5 mismatch for {out_path}; the file was removed, please run again.")

        if not zipfile.is_zipfile(out_path):
            continue
        print(f"   unzip {file['name']}")
        tmp_dir = os.path.join(dest, "_unzip_tmp")
        with zipfile.ZipFile(out_path) as archive:
            archive.extractall(tmp_dir)

        # Move the dataset (wherever sessions.csv sits inside the zip) up to ``dest``.
        root = _dataset_root(tmp_dir)
        if root is None:
            raise IOError(f"sessions.csv not found inside {file['name']}; unpacked files left in {tmp_dir}")
        for entry in os.listdir(root):
            target = os.path.join(dest, entry)
            if os.path.exists(target):
                shutil.rmtree(target) if os.path.isdir(target) else os.remove(target)
            shutil.move(os.path.join(root, entry), target)
        shutil.rmtree(tmp_dir)
        if not keep_zip:
            os.remove(out_path)

    print(f"   done: dataset in {dest}")
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download the Zenodo SWR dataset (closed-loop recordings).")
    parser.add_argument("--dest", default=DEFAULT_DEST, help=f"destination folder (default: {DEFAULT_DEST})")
    parser.add_argument("--keep-zip", action="store_true", help="keep the zip after unpacking")
    parser.add_argument("--list", action="store_true", help="only list the files")
    args = parser.parse_args(argv)
    download_zenodo_data(dest=args.dest, keep_zip=args.keep_zip, list_only=args.list)


if __name__ == "__main__":
    sys.exit(main())
