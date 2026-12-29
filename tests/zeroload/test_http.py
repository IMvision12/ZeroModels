import http.server
import json
import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from tests.zeroload.conftest import same, write_safetensors
from zeromodels.conversion.zeroload import (
    Checkpoint,
    SourceChanged,
    SourceError,
    engine,
    sources,
)

SHA = "a" * 40


class Hub(http.server.BaseHTTPRequestHandler):
    """A stand-in for the Hub and its CDN, with faults on demand."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, body=b"", headers=()):
        self.send_response(status)
        for key, value in dict(headers).items():
            self.send_header(key, value)
        if "Content-Length" not in dict(headers):
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        s = self.server
        path = self.path
        with s.lock:
            s.log.append((self.command, path, self.headers.get("Authorization")))
            busy = s.busy.pop(0) if s.busy and "/cdn/" not in path else None
        if busy == "limit":
            return self.reply(429, headers={"RateLimit": '"resolvers";r=0;t=275'})
        if busy:
            return self.reply(busy)
        if path.startswith("/api/models/"):
            files = [{"rfilename": n} for n in s.files]
            return self.reply(200, json.dumps({"sha": SHA, "siblings": files}).encode())
        if "/resolve/" in path:
            name = path.rsplit("/", 1)[1]
            if name.endswith(".json"):
                return self.reply(200, s.files[name])
            if s.gated and not self.headers.get("Authorization"):
                return self.reply(401)
            with s.lock:
                s.signature += 1
                signed = (
                    f"http://127.0.0.1:{s.server_port}/cdn/{name}?sig={s.signature}"
                )
            return self.reply(
                302,
                headers={
                    "Location": signed,
                    "X-Linked-Size": str(len(s.files[name])),
                    "X-Linked-ETag": f'"{s.etag}"',
                },
            )
        name, _, signature = path.removeprefix("/cdn/").partition("?sig=")
        data = s.files[name]
        start, stop = map(
            int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups()
        )
        with s.lock:
            fault = s.faults.pop(0) if s.faults else None
        if fault == "expired" or int(signature) <= s.expired:
            return self.reply(403)
        if isinstance(fault, int):
            return self.reply(fault, headers={"Retry-After": "0"})
        body = data[start : stop + 1]
        headers = {
            "Content-Range": f"bytes {start}-{stop}/{len(data)}",
            "Content-Length": str(len(body)),
        }
        if fault == "slow":
            self.send_response(206)
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            for i in range(0, len(body), 300):
                self.wfile.write(body[i : i + 300])
                time.sleep(0.03)
            return None
        if fault == "drop":
            self.send_response(206)
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body[: len(body) // 2])
            self.close_connection = True
            return None
        return self.reply(206, body, headers)


@pytest.fixture
def hub(tmp_path, rng, monkeypatch):
    real = {f"w{i}": rng.standard_normal((40, 30)).astype("float32") for i in range(12)}
    names = list(real)
    files, weight_map = {}, {}
    for n in range(3):
        name = f"model-{n}.safetensors"
        part = {k: real[k] for k in names[n::3]}
        files[name] = write_safetensors(tmp_path / name, part).read_bytes()
        weight_map |= dict.fromkeys(part, name)
    files["model.safetensors.index.json"] = json.dumps(
        {"weight_map": weight_map}
    ).encode()
    files["config.json"] = b'{"model_type": "toy"}'
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    server.files, server.faults, server.log = files, [], []
    server.busy = []
    server.lock, server.signature, server.expired = threading.Lock(), 0, 0
    server.etag, server.gated = "sha", False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(sources, "ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(sources, "hub_token", lambda: None)
    monkeypatch.setattr(engine, "TASK", 6000)
    monkeypatch.setattr(engine, "TILE", 900)
    server.waits = []
    monkeypatch.setattr(sources, "time", SimpleNamespace(sleep=server.waits.append))
    yield server, real
    server.shutdown()
    server.server_close()


def make_plan(**kwargs):
    checkpoint = Checkpoint("org/toy", **kwargs)
    return checkpoint.compile(lambda x: {k: v.T for k, v in x.items()}), checkpoint


def check(plan, real, **kwargs):
    from zeromodels.conversion.zeroload import ArraySink

    sink = ArraySink()
    stats = plan.load(sink, **kwargs)
    assert all(same(sink.arrays[k], real[k].T) for k in real)
    return stats


def test_streams_from_a_pinned_commit(hub):
    server, real = hub
    plan, checkpoint = make_plan()
    assert checkpoint.config == {"model_type": "toy"}
    assert plan.files[0].uri == f"hf://org/toy@{SHA}/model-0.safetensors"
    server.log.clear()
    stats = check(plan, real)
    assert stats.retries == 0
    # Each address is looked up at most once per thread, and never downloaded twice.
    assert stats.bytes_read == plan.nbytes


@pytest.mark.parametrize("fault", ["drop", 503, 429, "expired"])
def test_recovers_from(hub, fault):
    server, real = hub
    plan, _ = make_plan()
    server.faults = [fault, None, fault, fault, None, None, fault]
    stats = check(plan, real, workers=3)
    assert not server.faults
    if fault != "expired":
        assert stats.retries


def test_a_slow_connection_is_replaced(hub, monkeypatch):
    server, real = hub
    monkeypatch.setattr(engine, "SLOW_AFTER", 0.1)
    plan, _ = make_plan()
    server.faults = [None] * 6 + ["slow"]
    stats = check(plan, real, workers=2)
    assert stats.replaced == 1 and stats.retries == 0


def test_slow_means_slower_than_the_others():
    run = engine._Run([], None, None, 0, None)
    # All equally slow: 1 MB each in 10 seconds.
    assert not any(run._is_slow(10**6, 10, 10**6, 10) for _ in range(20))
    assert run._is_slow(10**5, 10, 10**5, 10)
    assert not run._is_slow(10**4, 1, 10**4, 1)  # too early to tell


def test_signed_addresses_that_expire_are_renewed(hub):
    server, real = hub
    plan, _ = make_plan()
    check(plan, real)
    server.expired = server.signature
    assert check(plan, real).retries == 0


def test_a_fresh_address_may_be_refused_for_a_moment(hub):
    server, real = hub
    plan, _ = make_plan()
    server.faults = ["expired"] * 5
    assert check(plan, real, workers=1).retries == 2


def test_planning_survives_a_busy_server(hub):
    server, real = hub
    server.busy = [503, None, 500, None, 503, 503]
    server.faults = ["drop", 503, None, 429]
    plan, _ = make_plan()
    assert not server.busy and not server.faults and len(server.waits) >= 5
    check(plan, real)


def test_waits_as_long_as_the_hub_asks(hub):
    server, _ = hub
    server.busy = ["limit"]
    with pytest.warns(UserWarning, match="275 seconds"):
        make_plan()
    assert len(server.waits) == 1 and server.waits[0] >= 275


def test_planning_gives_up_in_the_end(hub):
    server, _ = hub
    server.busy = [503] * 1000
    with pytest.raises(sources.TransientError, match="503"):
        make_plan()
    assert len(server.waits) == sources.RETRIES


def test_gives_up_in_the_end(hub):
    server, _ = hub
    plan, _ = make_plan()
    server.faults = [503] * 1000
    with pytest.raises(sources.TransientError, match="503"):
        plan.load(workers=2)


def test_a_replaced_file_is_refused(hub):
    server, _ = hub
    plan, _ = make_plan()
    server.etag = "another"
    plan.reader = sources.Reader()
    with pytest.raises(SourceChanged):
        plan.load()


def test_token_goes_to_the_hub_and_nowhere_else(hub):
    server, real = hub
    server.gated = True
    with pytest.raises(SourceError, match="gated"):
        make_plan()
    plan, _ = make_plan(token="secret")
    # The CDN shares the test server's address, so compare by path. A real CDN has
    # another host, which the endpoint check covers.
    check(plan, real)
    assert all(
        auth == "Bearer secret" for _, p, auth in server.log[-20:] if "/resolve/" in p
    )


def test_token_is_not_sent_to_another_host(hub, monkeypatch):
    server, _ = hub
    url = f"http://127.0.0.1:{server.server_port}/org/toy/resolve/x/config.json"
    monkeypatch.setattr(sources, "ENDPOINT", "https://huggingface.co")
    server.log.clear()
    sources.Reader("secret").get(url)
    assert server.log[-1][2] is None


def test_a_server_without_ranges_is_refused(hub, monkeypatch):
    server, _ = hub
    plan, _ = make_plan()
    monkeypatch.setattr(Hub, "do_GET", lambda self: self.reply(200, b"x" * 10))
    with pytest.raises(SourceError, match="range|report|not the file"):
        plan.load()


def test_read_one_row(hub):
    _, real = hub
    plan, _ = make_plan()
    assert same(np.asarray(plan["w5"][:, 3]), real["w5"][3])
