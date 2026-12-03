"""
Download NOAA OISST weekly sea surface temperature data
=======================================================
Downloads ``sst.wkmean.1990-present.nc`` from NOAA PSL and saves it to a
configurable destination.  Skips download if the file already exists.

Usage
-----
    python download_data.py --dest ./data/sst.wkmean.1990-present.nc
"""

import argparse
import urllib.request
from pathlib import Path


URL = "https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2/sst.wkmean.1990-present.nc"


def _progress_hook():
    state = {'total': 0, 'downloaded': 0}
    def hook(block_num, block_size, total_size):
        if state['total'] == 0 and total_size > 0:
            state['total'] = total_size
            print(f"file size: {total_size / 1e9:.2f} GB")
        state['downloaded'] += block_size
        if state['total'] > 0:
            pct = min(100.0, 100.0 * state['downloaded'] / state['total'])
            mb  = state['downloaded'] / 1e6
            print(f"\r  {pct:5.1f}%  {mb:8.1f} MB", end='', flush=True)
    return hook


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dest', type=str,
                   default='./data/sst.wkmean.1990-present.nc',
                   help="Destination file path.")
    args = p.parse_args()

    dest = Path(args.dest).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"file already exists: {dest}")
        return

    print(f"downloading NOAA OISST weekly SST")
    print(f"  url : {URL}")
    print(f"  dest: {dest}")
    urllib.request.urlretrieve(URL, str(dest), reporthook=_progress_hook())
    print(f"\ndone: {dest}")


if __name__ == "__main__":
    main()
