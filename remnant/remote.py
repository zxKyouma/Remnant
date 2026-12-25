"""Reads parts of NWB files on the DANDI archive without downloading whole files."""

import http.client
import io
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

API = "https://api.dandiarchive.org/api"
BLOCK = 1 << 18
CONNECTIONS = 16
ATTEMPTS = 6


def _retry(read):
    for attempt in range(ATTEMPTS):
        try:
            return read()
        except (OSError, http.client.HTTPException):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(1 + attempt)


def _json(url):
    def read():
        with urllib.request.urlopen(url, timeout=60) as response:
            return json.load(response)

    return _retry(read)


def list_files(dandiset, version):
    """Files of a dandiset sorted by path: dicts with path, size and asset_id."""
    url = f"{API}/dandisets/{dandiset}/versions/{version}/assets/?page_size=200"
    files = []
    while url:
        page = _json(url)
        files += page["results"]
        url = page["next"]
    return sorted(files, key=lambda file: file["path"])


class RemoteFile(io.RawIOBase):
    """Read-only file that fetches blocks of 256 kB when they are needed and keeps them."""

    def __init__(self, file):
        details = _json(f"{API}/assets/{file['asset_id']}/")
        self.url = next(url for url in details["contentUrl"] if "s3" in url)
        self.size = file["size"]
        self.blocks = {}
        self.place = 0
        self.pool = ThreadPoolExecutor(CONNECTIONS)
        self.lock = threading.Lock()

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        self.place = offset + (0, self.place, self.size)[whence]
        return self.place

    def tell(self):
        return self.place

    def fetch(self, start, stop):
        def read():
            request = urllib.request.Request(
                self.url, headers={"Range": f"bytes={start}-{stop - 1}"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if len(data) != stop - start:
                raise OSError("incomplete answer")
            return data

        return _retry(read)

    def _block(self, index):
        if index not in self.blocks:
            start = index * BLOCK
            data = self.fetch(start, min(start + BLOCK, self.size))
            with self.lock:
                self.blocks[index] = data
        return self.blocks[index]

    def prepare(self, start, length):
        """Fetches a range in parallel, so that later reads are fast."""
        list(self.pool.map(self._block, range(start // BLOCK, (start + length - 1) // BLOCK + 1)))

    def readinto(self, buffer):
        wanted = min(len(buffer), self.size - self.place)
        done = 0
        while done < wanted:
            index, offset = divmod(self.place, BLOCK)
            piece = self._block(index)[offset : offset + wanted - done]
            buffer[done : done + len(piece)] = piece
            done += len(piece)
            self.place += len(piece)
        return wanted

    def close(self):
        if not self.closed:
            self.pool.shutdown()
            self.blocks.clear()
        super().close()


class RemoteNWB:
    """An NWB file that is opened by address. Use as a context manager."""

    def __init__(self, file):
        self.remote = RemoteFile(file)
        self.remote.prepare(0, min(1 << 20, self.remote.size))
        tail = min(1 << 19, self.remote.size)
        self.remote.prepare(self.remote.size - tail, tail)
        self.h5 = h5py.File(io.BufferedReader(self.remote, 1 << 16), "r")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.h5.close()
        self.remote.close()

    def read(self, name, start=0, stop=None):
        """Rows start to stop of a dataset. Contiguous datasets are fetched in parallel."""
        dataset = self.h5[name]
        stop = len(dataset) if stop is None else stop
        offset = dataset.id.get_offset()
        if offset is None or dataset.chunks is not None or stop <= start:
            return dataset[start:stop]
        row = dataset.dtype.itemsize * int(np.prod(dataset.shape[1:], dtype=int))
        edges = range(offset + start * row, offset + stop * row, 6 * BLOCK)
        end = offset + stop * row
        parts = self.remote.pool.map(
            lambda first: self.remote.fetch(first, min(first + 6 * BLOCK, end)), edges
        )
        data = np.frombuffer(b"".join(parts), dataset.dtype)
        return data.reshape((stop - start, *dataset.shape[1:]))

    def text(self, name):
        return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in self.h5[name][()]])
