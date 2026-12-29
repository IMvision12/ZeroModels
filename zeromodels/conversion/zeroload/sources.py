"""Where checkpoint bytes come from: Hugging Face, any HTTPS server, or local disk.

Everything here answers one question, "give me bytes ``start:stop`` of this file", and
reads them straight into a buffer the caller owns.
"""

import http.client
import json
import os
import random
import re
import ssl
import struct
import threading
import time
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from zeromodels.conversion.zeroload.codecs import find_codes
from zeromodels.conversion.zeroload.kernels import DTYPES
from zeromodels.conversion.zeroload.trace import Tensor, TracedArray, tracing

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
_HF_URI = re.compile(r"hf://([^/@]+/[^/@]+)@([^/]+)/(.+)")
_REPO_ID = re.compile(r"[\w.-]+/[\w.-]+")
_MAX_HEADER = 100_000_000
_TIMEOUT = 30
RETRIES = 8  # in a row, without any progress
COMPUTE_WARNING = 1 << 30  # bytes


class SourceError(Exception):
    """A source cannot be read, and trying again will not help."""


class SourceChanged(SourceError):
    """A source file is not the one the weight map was made from."""


class TransientError(Exception):
    """A read failed in a way that is worth retrying."""

    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class SourceFile:
    """A file and what identifies its content.

    ``uri`` is ``hf://org/repo@commit/path``, an ``https://`` URL or a local path. For
    a file on the Hub ``etag`` is its SHA-256.
    """

    uri: str
    size: int
    etag: str | None = None


def wait_after(failure, attempt):
    """Sleep before trying again after a :class:`TransientError`."""
    wait = failure.retry_after
    if wait is None:
        wait = min(30, 0.5 * 2**attempt)
    elif wait > 10:
        warnings.warn(
            f"The server allows no more requests for {wait:.0f} seconds; waiting. On "
            "the Hugging Face Hub a token (HF_TOKEN) raises the limit.",
            stacklevel=2,
        )
    time.sleep(wait * random.uniform(1, 1.3))


def persist(function, *args):
    """``function(*args)``, tried again when the network or the server fails."""
    for attempt in range(1, RETRIES + 1):
        try:
            return function(*args)
        except TransientError as failure:
            wait_after(failure, attempt)
    return function(*args)


def hub_token():
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    return get_token()


def _ssl_context():
    context = ssl.create_default_context()
    try:
        import certifi

        context.load_verify_locations(certifi.where())
    except ImportError:
        pass
    return context


class Reader:
    """Opens byte ranges. Safe to share between threads.

    Each thread keeps its connections and file handles open between reads. A Hub file
    is resolved to its signed CDN address once, and again when that address expires.
    """

    def __init__(self, token=None):
        self._token = token
        self._local = threading.local()
        self._lock = threading.Lock()
        self._addresses = {}
        self._ssl = None

    def open(self, file, start, stop):
        """A stream over ``file[start:stop]`` with a ``readinto`` that fills its
        argument or raises."""
        if file.uri.startswith(("hf://", "https://", "http://")):
            return self._open_http(file, start, stop)
        return self._open_local(file, start)

    def read(self, file, start, stop):
        data = bytearray(stop - start)
        self.open(file, start, stop).readinto(memoryview(data))
        return data

    # Local files

    def _open_local(self, file, start):
        handles = self._local.__dict__.setdefault("handles", {})
        handle = handles.get(file.uri)
        if handle is None:
            try:
                handle = open(file.uri, "rb", buffering=0)
            except OSError as error:
                raise SourceError(f"Cannot open {file.uri}: {error}") from None
            info = os.fstat(handle.fileno())
            if (info.st_size, f"mtime:{info.st_mtime_ns}") != (file.size, file.etag):
                handle.close()
                raise SourceChanged(
                    f"{file.uri} changed after its weight map was made."
                )
            handles[file.uri] = handle
        handle.seek(start)
        return _Stream(handle, file.uri)

    # HTTP

    def _open_http(self, file, start, stop):
        url = self._addresses.get(file.uri) or self._resolve(file)
        response, connection = self._request("GET", url, {"Range": _range(start, stop)})
        if response.status in (401, 403) and file.uri.startswith("hf://"):
            # Signed CDN addresses expire.
            connection.close()
            url = self._resolve(file)
            response, connection = self._request(
                "GET", url, {"Range": _range(start, stop)}
            )
            if response.status in (401, 403):
                # The Hub has just granted access, so this is not a missing license.
                connection.close()
                raise TransientError(f"{file.uri}: HTTP {response.status}")
        self._check(response, connection, file.uri, (206,))
        total = response.headers.get("Content-Range", "").rpartition("/")[2]
        if total != str(file.size):
            connection.close()
            raise SourceChanged(f"{file.uri} is {total} bytes, expected {file.size}.")
        return _Stream(response, file.uri, connection)

    def _resolve(self, file):
        """The address that serves ``file``, after checking that it is the same file."""
        uri = file.uri
        if not uri.startswith("hf://"):
            with self._lock:
                self._addresses[uri] = uri
            return uri
        url, size, etag = self.locate(uri)
        if (size, etag) != (file.size, file.etag):
            raise SourceChanged(f"{uri} is not the file its weight map was made from.")
        with self._lock:
            self._addresses[uri] = url
        return url

    def locate(self, uri):
        """``(address, size, etag)`` of a Hub or HTTP file."""
        url, auth = hub_url(uri), True
        size = etag = None
        for _ in range(5):
            response, connection = self._request("HEAD", url, {}, auth=auth)
            response.read()
            headers = response.headers
            size = size or headers.get("X-Linked-Size")
            etag = etag or headers.get("X-Linked-ETag")
            if response.status not in (301, 302, 303, 307, 308):
                self._check(response, connection, uri, (200,))
                break
            url = urllib.parse.urljoin(url, headers["Location"])
            if size and etag:
                break
        size = size or headers.get("Content-Length")
        etag = (etag or headers.get("ETag") or "").removeprefix("W/").strip('"')
        if size is None:
            raise SourceError(f"{uri} does not report its size.")
        return url, int(size), etag or None

    def get(self, url):
        """The whole body of a small file, following redirects."""
        for _ in range(5):
            response, connection = self._request("GET", url, {})
            if response.status in (301, 302, 303, 307, 308):
                response.read()
                url = urllib.parse.urljoin(url, response.headers["Location"])
                continue
            self._check(response, connection, url.partition("?")[0], (200,))
            return response.read()
        raise SourceError("Too many redirects.")

    def _request(self, method, url, headers, auth=True):
        parts = urllib.parse.urlsplit(url)
        headers = {"User-Agent": "zeromodels", "Accept-Encoding": "identity", **headers}
        # The token is for the Hub alone, never for the server it redirects to.
        if auth and url.startswith(ENDPOINT + "/"):
            token = self._token or hub_token()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        pool = self._local.__dict__.setdefault("connections", {})
        key = (parts.scheme, parts.netloc)
        for fresh in (False, True):
            connection = pool.get(key)
            if connection is None:
                fresh = True
                connection = pool[key] = self._connect(*key)
            try:
                connection.request(method, target, headers=headers)
                return connection.getresponse(), connection
            except (OSError, http.client.HTTPException) as error:
                connection.close()
                # A server may close an idle connection: try once on a new one.
                if fresh:
                    raise TransientError(f"{parts.netloc}: {error!r}") from error
        raise AssertionError

    def _connect(self, scheme, netloc):
        if scheme == "http":
            return http.client.HTTPConnection(netloc, timeout=_TIMEOUT)
        proxy = _proxy(scheme, netloc)
        with self._lock:
            self._ssl = self._ssl or _ssl_context()
        connection = http.client.HTTPSConnection(
            proxy or netloc, timeout=_TIMEOUT, context=self._ssl
        )
        if proxy:
            connection.set_tunnel(netloc)
        return connection

    @staticmethod
    def _check(response, connection, name, expected):
        status = response.status
        if status in expected:
            return
        retry_after = response.headers.get("Retry-After", "")
        if status == 429 and not retry_after:
            # The Hub's way to say it: RateLimit: "resolvers";r=0;t=275
            reset = re.search(r";t=(\d+)", response.headers.get("RateLimit", ""))
            retry_after = reset[1] if reset else ""
        connection.close()
        if status in (408, 429) or status >= 500:
            wait = float(retry_after) if retry_after.isdigit() else None
            raise TransientError(f"{name}: HTTP {status}", wait)
        if status in (401, 403):
            raise SourceError(
                f"{name}: access denied. If the model is gated, accept its license on "
                "the Hub and set HF_TOKEN."
            )
        if status == 200:
            raise SourceError(f"{name}: the server does not support range requests.")
        raise SourceError(f"{name}: HTTP {status}")


class _Stream:
    def __init__(self, raw, name, connection=None):
        self._raw, self._name, self._connection = raw, name, connection

    def readinto(self, view):
        view = memoryview(view).cast("B")
        done = 0
        try:
            while done < len(view):
                count = self._raw.readinto(view[done:])
                if not count:
                    raise TransientError(f"{self._name}: the stream ended early")
                done += count
        except (OSError, http.client.HTTPException) as error:
            self.close()
            raise TransientError(f"{self._name}: {error!r}") from error
        except TransientError:
            self.close()
            raise

    def close(self):
        """Drop the connection of a stream that was not read to its end."""
        if self._connection is not None:
            self._connection.close()


def _proxy(scheme, netloc):
    if urllib.request.proxy_bypass(netloc.partition(":")[0]):
        return None
    url = urllib.request.getproxies().get(scheme)
    return urllib.parse.urlsplit(url).netloc if url else None


def _range(start, stop):
    return f"bytes={start}-{stop - 1}"


def hub_url(uri):
    match = _HF_URI.fullmatch(uri)
    if match is None:
        return uri
    repo, revision, path = match.groups()
    return f"{ENDPOINT}/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"


class Checkpoint(dict):
    """``{name: TracedArray}`` for the safetensors files of a model.

    Opening one reads the headers alone, a few MB even for a model of several TB.
    ``files`` are the files, ``root`` is where they live and ``config`` is the parsed
    ``config.json`` when there is one.

    Weights stored in a compressed form with a scale table (see
    ``codecs``) appear as the float weights they stand for, without the
    table. ``raw=True`` shows the stored tensors instead.
    """

    def __init__(self, source, revision="main", token=None, reader=None, raw=False):
        super().__init__()
        self.reader = reader or Reader(token)
        self.config = None
        self.bytes_computed = 0
        path = Path(source)
        if path.exists():
            self.root, names = self._local(path)
        elif str(source).startswith(("https://", "http://")):
            self.root, _, name = str(source).rpartition("/")
            names = self._index(name) if name.endswith(".json") else [name]
        elif _REPO_ID.fullmatch(str(source)):
            self.root, names = self._hub(str(source), revision)
        else:
            raise SourceError(f"{source!r} is not a path, a URL or an org/repo id.")

        with ThreadPoolExecutor(min(16, len(names))) as pool:
            self.files = list(
                pool.map(lambda name: self._describe(f"{self.root}/{name}"), names)
            )
        self._fill(raw)

    @classmethod
    def reopen(cls, files, reader, config=None):
        """The checkpoint made of ``files``, for example those of a plan."""
        self = cls.__new__(cls)
        dict.__init__(self)
        self.reader, self.config, self.files = reader, config, list(files)
        self.root = self.files[0].uri.rpartition("/")[0] if self.files else ""
        self.bytes_computed = 0
        self._fill(raw=False)
        return self

    def _fill(self, raw):
        with ThreadPoolExecutor(16) as pool:
            headers = list(pool.map(self._header, self.files))
        tensors = {}
        for number, (file, header) in enumerate(zip(self.files, headers)):
            tensors |= _parse_header(header, number, file)
        codes = {} if raw else find_codes(tensors, self.config)
        hidden = set().union(*(hides for _, _, hides in codes.values()))
        self.coded = set(codes)
        tensors = {n: t for n, t in tensors.items() if n not in hidden}
        tensors |= {name: tensor for name, (tensor, _, _) in codes.items()}
        for name, tensor in tensors.items():
            self[name] = TracedArray.from_tensor(tensor, self.materialize)

    def materialize(self, array):
        """Real values, for an operation that is more than a move."""
        from zeromodels.conversion.zeroload.engine import read_array

        before, self.bytes_computed = (
            self.bytes_computed,
            self.bytes_computed + array.nbytes,
        )
        if before <= COMPUTE_WARNING < self.bytes_computed:
            warnings.warn(
                "This converter computes with the weights instead of only moving them, "
                "so they are being read now, and the plan will be slower to make.",
                stacklevel=2,
            )
        return read_array(array, self.files, self.reader)

    def compile(self, convert, meta=None):
        """The ``plan.Plan`` of ``convert(checkpoint)``.

        ``convert`` takes a ``{name: array}`` checkpoint and returns ``{name: array}``.
        It is ordinary numpy code: write it as if the values were there.
        """
        from zeromodels.conversion.zeroload.plan import Plan

        with tracing():
            weights = convert(self)
        return Plan(weights, self.files, meta, reader=self.reader)

    @property
    def nbytes(self):
        return sum(array.nbytes for array in self.values())

    def unused(self, arrays):
        """Names of the checkpoint tensors that none of ``arrays`` reads."""
        used = {
            (piece.tensor.file, piece.tensor.offset)
            for array in arrays
            if isinstance(array, TracedArray)
            for piece in array.pieces
        }
        return [
            name
            for name, array in self.items()
            if array.pieces
            and (array.pieces[0].tensor.file, array.pieces[0].tensor.offset) not in used
        ]

    def _local(self, path):
        if path.is_file():
            return str(path.parent), [path.name]
        config = path / "config.json"
        if config.exists():
            self.config = json.loads(config.read_text("utf-8"))
        if (path / "model.safetensors").exists():
            return str(path), ["model.safetensors"]
        index = path / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text("utf-8"))["weight_map"]
            return str(path), sorted(set(weight_map.values()))
        names = sorted(p.name for p in path.glob("*.safetensors"))
        if not names:
            raise SourceError(f"No .safetensors files in {path}.")
        return str(path), names

    def _hub(self, repo, revision):
        quoted = urllib.parse.quote(revision, safe="")
        info = json.loads(
            persist(self.reader.get, f"{ENDPOINT}/api/models/{repo}/revision/{quoted}")
        )
        # Pin the commit: the map must keep pointing at these exact bytes.
        root = f"hf://{repo}@{info['sha']}"
        present = {s["rfilename"] for s in info["siblings"]}
        if "config.json" in present:
            url = hub_url(f"{root}/config.json")
            self.config = json.loads(persist(self.reader.get, url))
        self.root = root
        if "model.safetensors" in present:
            return root, ["model.safetensors"]
        if "model.safetensors.index.json" in present:
            return root, self._index("model.safetensors.index.json")
        raise SourceError(
            f"{repo} has no model.safetensors, and a .bin checkpoint cannot be streamed."
        )

    def _index(self, name):
        index = json.loads(persist(self.reader.get, hub_url(f"{self.root}/{name}")))
        return sorted(set(index["weight_map"].values()))

    def _describe(self, uri):
        if uri.startswith(("hf://", "https://", "http://")):
            _, size, etag = persist(self.reader.locate, uri)
            return SourceFile(uri, size, etag)
        info = os.stat(uri)
        return SourceFile(uri, info.st_size, f"mtime:{info.st_mtime_ns}")

    def _header(self, file):
        # One request covers nearly every header; a longer one takes a second.
        head = persist(self.reader.read, file, 0, min(file.size, 1 << 18))
        if len(head) < 8:
            raise SourceError(f"{file.uri} is not a safetensors file.")
        (length,) = struct.unpack("<Q", head[:8])
        if length > min(_MAX_HEADER, file.size - 8):
            raise SourceError(f"{file.uri} is not a safetensors file.")
        if 8 + length > len(head):
            head += persist(self.reader.read, file, len(head), 8 + length)
        return bytes(head[: 8 + length])


def _parse_header(raw, number, file):
    out = {}
    for name, info in json.loads(raw[8:]).items():
        if name == "__metadata__":
            continue
        dtype = DTYPES.get(info["dtype"])
        if dtype is None:
            raise SourceError(f"{name}: unsupported dtype {info['dtype']}.")
        start, stop = info["data_offsets"]
        tensor = Tensor(name, number, len(raw) + start, tuple(info["shape"]), dtype)
        if tensor.size != stop - start or len(raw) + stop > file.size:
            raise SourceError(
                f"{file.uri}: the header entry of {name} is inconsistent."
            )
        out[name] = tensor
    return out
