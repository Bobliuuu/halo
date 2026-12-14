"""vLLM's pipelined chunks: chunk k+1 is declared only once chunk k's broadcast retired, as only then is the engine's
call for k running and k+1 sure to queue behind it; a failed earlier call aborts the transport, freeing a broadcast no
engine will receive; and the update closes only after every chunk's reply."""

import threading
import time
from types import SimpleNamespace

import pytest
import requests
import torch

from halo.trainers.grpo.online import _OpenPushAtOptimizerStep
from halo.weight_sync.clients import base as client_base
from halo.weight_sync.clients import vllm as wsc
from halo.weight_sync.clients.server_calls import AsyncCall
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from tests.common.fake_engines import FakeVLLMServer
from tests.common.weight_sync import offline_client, push

_WAIT_S = 10.0
_QUIET_S = 0.2


class _Retirement:
    """A broadcast's event, retired when the test says the engine received the chunk."""

    def __init__(self) -> None:
        self.retired = threading.Event()

    def query(self) -> bool:
        return self.retired.is_set()


class _Engine:
    """A vLLM engine behind the client's transport hooks: logs each call in order, holds each update call's reply and
    each broadcast's retirement until the test releases them."""

    def __init__(
        self,
        client: VLLMWeightSyncClient,
        *,
        refuse: str | None = None,
        retire_at_once: bool = False,
        answer_at_once: bool = False,
    ):
        self.log: list[tuple] = []
        self.replies: list[threading.Event] = []
        self.retirements: list[_Retirement] = []
        self._refuse = refuse
        self._retire_at_once = retire_at_once
        self._answer_at_once = answer_at_once
        client.prepare_chunk_send = lambda chunk: None
        client.declare_chunk = self._declare
        client.send_chunk = lambda chunk: self.log.append(("send", _names(chunk)))
        client.record_chunk_sent = self._record
        client._start_engine_update = lambda: self.log.append(("open",))
        client.end_engine_update = lambda *, flushed: self.log.append(("close",))
        client.abort_transport = lambda: self.log.append(("abort",))
        client.release_send_buffers = lambda: None
        client._lift_pause = lambda timeout, context: None

    def _declare(self, chunk, final: bool) -> AsyncCall:
        names = _names(chunk)
        self.log.append(("declare", names))
        reply = threading.Event()
        if self._answer_at_once:
            reply.set()
        self.replies.append(reply)

        def answer():
            if self._refuse in names:
                raise RuntimeError(f"engine refused {self._refuse}")
            if not reply.wait(_WAIT_S):
                raise TimeoutError("the test never released this reply")

        return AsyncCall(answer, name="/update_weights")

    def _record(self) -> list[_Retirement]:
        retirement = _Retirement()
        if self._retire_at_once:
            retirement.retired.set()
        self.retirements.append(retirement)
        return [retirement]

    def calls(self, kind: str) -> list[list[str]]:
        return [entry[1] for entry in self.log if entry[0] == kind]


def _names(chunk) -> list[str]:
    return [name for name, _ in chunk]


def _until(condition) -> None:
    deadline = time.monotonic() + _WAIT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting on the push"
        time.sleep(0.005)


def _params() -> list[tuple[str, torch.Tensor]]:
    # One chunk per tensor at the 16-byte budget.
    return [(name, torch.zeros(8, dtype=torch.bfloat16)) for name in ("a", "b", "c")]


@pytest.fixture(autouse=True)
def tiny_chunks_pipeline(monkeypatch):
    """The test chunks are bytes long; production pipelines only chunks too large to sit in NCCL's FIFOs."""
    monkeypatch.setattr(client_base, "PIPELINED_CHUNK_MIN_BYTES", 0)


@pytest.fixture
def client(monkeypatch) -> VLLMWeightSyncClient:
    monkeypatch.setattr(client_base, "WEIGHT_SYNC_CHUNK_BYTES", 16)
    monkeypatch.setattr(client_base, "PIPELINED_CHUNK_BYTES", 16)
    return offline_client(VLLMWeightSyncClient)


def _push_in_background(client) -> tuple[threading.Thread, list]:
    outcome: list = []

    def run():
        try:
            push(client, _params())
            outcome.append(None)
        except BaseException as e:
            outcome.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def test_only_vllm_pipelines():
    assert VLLMWeightSyncClient.PIPELINES_CHUNKS is True
    assert SGLangWeightSyncClient.PIPELINES_CHUNKS is False


def test_the_next_chunk_waits_for_the_last_broadcast_to_retire_not_for_its_reply(client):
    engine = _Engine(client)
    thread, outcome = _push_in_background(client)

    _until(lambda: engine.calls("send") == [["a"]])
    time.sleep(_QUIET_S)
    assert engine.calls("declare") == [["a"]], "b was declared before a's broadcast retired: the calls could swap"

    engine.retirements[0].retired.set()
    _until(lambda: engine.calls("send") == [["a"], ["b"]])
    assert not engine.replies[0].is_set(), "b went out while a's reply was still held, as pipelining intends"

    engine.retirements[1].retired.set()
    _until(lambda: len(engine.calls("send")) == 3)
    assert len(engine.retirements) == 2, "the tail recorded events: it should wait for its own reply"
    for reply in engine.replies:
        reply.set()
    thread.join(_WAIT_S)
    assert outcome == [None]
    assert engine.calls("declare") == [["a"], ["b"], ["c"]]
    assert engine.log[-1] == ("close",)


def test_the_close_waits_for_every_reply(client):
    engine = _Engine(client, retire_at_once=True)
    thread, outcome = _push_in_background(client)

    _until(lambda: len(engine.calls("send")) == 3)
    time.sleep(_QUIET_S)
    assert ("close",) not in engine.log, "the update closed while chunks were still loading"

    engine.replies[0].set()
    engine.replies[1].set()
    time.sleep(_QUIET_S)
    assert ("close",) not in engine.log, "the update closed before the last chunk's reply"

    engine.replies[2].set()
    thread.join(_WAIT_S)
    assert outcome == [None]
    assert engine.log[-1] == ("close",)


def test_a_failed_earlier_call_aborts_the_transport_and_raises_its_error(client):
    engine = _Engine(client, refuse="a")
    thread, outcome = _push_in_background(client)

    thread.join(_WAIT_S)
    assert len(outcome) == 1 and isinstance(outcome[0], RuntimeError), outcome
    assert "engine refused a" in str(outcome[0])
    assert ("abort",) in engine.log, "a broadcast with no receiver was left queued"
    assert engine.calls("declare") == [["a"]], "a chunk was declared after the engine refused the one before"
    assert ("close",) not in engine.log


class _RetiredAtOnce:
    """A broadcast event of a transport whose sends land as soon as they are queued."""

    def query(self) -> bool:
        return True


class _FakeCommunicator:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.aborted = False

    def abort(self) -> None:
        self.aborted = True


@pytest.fixture
def server():
    fake = FakeVLLMServer()
    yield fake
    fake.close()


@pytest.fixture
def served_client(server, monkeypatch) -> VLLMWeightSyncClient:
    """A client of the fake vLLM server whose chunks pipeline: its sends record events, which retire at once."""
    monkeypatch.setattr(client_base, "CLEANUP_TIMEOUT_S", 5)
    monkeypatch.setattr(client_base, "CHUNK_SYNC_TIMEOUT_S", 10)
    monkeypatch.setattr(wsc, "HTTP_PROBE_TIMEOUT_S", 5)
    monkeypatch.setattr(wsc, "CHUNK_SYNC_TIMEOUT_S", 10)
    monkeypatch.setattr(wsc, "broadcast_packed", lambda buffers, **kwargs: None)
    monkeypatch.setattr(client_base, "WEIGHT_SYNC_CHUNK_BYTES", 512)
    monkeypatch.setattr(client_base, "PIPELINED_CHUNK_BYTES", 512)
    handle = VLLMWeightSyncClient(base_url=server.url, connection_timeout=5.0)
    handle._transport = _FakeCommunicator()
    handle.record_chunk_sent = lambda: [_RetiredAtOnce()]
    return handle


def test_a_chunk_refused_mid_stream_still_leaves_the_engine_paused_when_its_reply_comes_late(server, served_client):
    """The refusal of a pipelined chunk reaches the trainer after the next chunk went out, and the engine, holding a
    part-written model, must stay paused and refuse the next sync as when the refusal came at once."""
    for name in ("a", "b"):  # 1 KiB each: the second crosses the budget, so the first chunk goes out
        served_client.update_named_param(name, torch.zeros(512, dtype=torch.bfloat16))
    _until(lambda: server.count("POST /update_weights") == 1)

    server.status["/update_weights"] = 500
    with pytest.raises(requests.exceptions.HTTPError, match="500"):
        served_client.update_named_param("c", torch.zeros(512, dtype=torch.bfloat16))
        served_client.finish_weight_update()
    served_client.abort_weight_update()

    assert server.count("POST /resume") == 0, "an engine holding a half-written model was resumed"
    # The close's own cleanup ends the session, as for a refused tail chunk without pipelining; the pause stays.
    assert server.paused is True
    with pytest.raises(RuntimeError, match="RESTART"):
        push(served_client, [("d", torch.zeros(4, dtype=torch.bfloat16))])


def test_a_chunk_too_small_to_prove_its_receipt_waits_for_its_reply(client, monkeypatch):
    """A broadcast that fits in NCCL's FIFOs retires with no receiver running, so it proves nothing about the order of
    the engine's calls: such a chunk waits for its reply, as without pipelining."""
    monkeypatch.setattr(client_base, "PIPELINED_CHUNK_MIN_BYTES", 16)
    engine = _Engine(client, retire_at_once=True)
    thread, outcome = _push_in_background(client)

    _until(lambda: engine.calls("send") == [["a"]])
    time.sleep(_QUIET_S)
    assert engine.calls("declare") == [["a"]], "b went out behind a chunk whose retirement proves nothing"
    assert engine.retirements == []

    for _ in range(3):
        _until(lambda: len(engine.replies) > sum(reply.is_set() for reply in engine.replies))
        engine.replies[-1].set()
    thread.join(_WAIT_S)
    assert outcome == [None]
    assert engine.calls("declare") == [["a"], ["b"], ["c"]]


def test_a_pipelining_client_cuts_its_chunks_once_the_budget_is_crossed(client, monkeypatch):
    """Cut before the budget, gpt-oss-20b's chunks alternate 1012 MiB and 506 MiB, and the smaller ones could not
    pipeline; cut once crossed, every chunk but the tail holds at least the budget."""
    monkeypatch.setattr(client, "_cuts_past_budget", lambda: True)  # a CUDA transport's rule, run on the host
    engine = _Engine(client, retire_at_once=True, answer_at_once=True)

    push(client, [(name, torch.zeros(5, dtype=torch.bfloat16)) for name in ("a", "b", "c")])  # 10 bytes, budget 16

    assert engine.calls("declare") == [["a", "b"], ["c"]]


def test_a_scoped_push_opens_the_engine_update_before_its_first_chunk(server, served_client):
    """The open's identity read, pause and session run on a thread from the scope on, beside the first gathers."""
    served_client.scope_co_load_groups(["model.layers.0.mlp"])
    server.wait_for_request("POST /start_weight_update", timeout=_WAIT_S)
    assert server.paused and server.update_open and server.count("POST /update_weights") == 0

    push(served_client, [("a", torch.zeros(4, dtype=torch.bfloat16))])

    assert server.count("POST /pause") == 1 and server.count("POST /start_weight_update") == 1
    assert server.count("POST /update_weights") == 1
    assert not server.paused and not server.update_open


def test_a_failed_early_open_fails_the_push_and_leaves_the_engine_serving(server, served_client):
    server.status["/pause"] = 500
    served_client.scope_co_load_groups(["model.layers.0.mlp"])

    with pytest.raises(Exception, match="/pause"):
        push(served_client, [("a", torch.zeros(4, dtype=torch.bfloat16))])

    assert server.count("POST /update_weights") == 0
    assert not server.paused, "a pause the failed open took was never lifted"


def test_an_abort_before_any_chunk_closes_an_early_open(server, served_client):
    """A gather that fails before the first chunk aborts; the update the scope opened must still close and resume."""
    served_client.scope_co_load_groups(["model.layers.0.mlp"])
    served_client.abort_weight_update()

    assert server.count("POST /start_weight_update") == 1
    assert not server.update_open and not server.paused


def test_only_the_first_chunk_and_the_close_wait_on_the_host_for_the_snapshot_copies(client, monkeypatch):
    """Once the update is open the packing waits for the copies on the device, so the gather loop never blocks on them;
    the first chunk still does, before the engine is quiesced, and the close does before it ends the update."""
    engine = _Engine(client, retire_at_once=True, answer_at_once=True)
    waits = []
    monkeypatch.setattr(client, "complete_snapshots", lambda: waits.append(len(engine.calls("declare"))))

    push(client, _params())

    assert engine.calls("declare") == [["a"], ["b"], ["c"]]
    assert waits == [0, 2], "the copies were waited on at a chunk after the open"


def test_a_threaded_sender_sends_every_chunk_in_order_and_closes_after_them(client, monkeypatch):
    """The gather loop hands chunks to a sender thread; the close waits for every handed-off chunk first."""
    monkeypatch.setattr(client, "_sends_on_thread", lambda: True)
    engine = _Engine(client, retire_at_once=True, answer_at_once=True)

    push(client, _params())

    assert engine.calls("declare") == [["a"], ["b"], ["c"]]
    assert engine.log[-1] == ("close",)
    assert client._sender is None, "the sender thread outlived its push"


def test_a_threaded_senders_failure_is_raised_by_the_push_and_closes_nothing(client, monkeypatch):
    monkeypatch.setattr(client, "_sends_on_thread", lambda: True)
    engine = _Engine(client, refuse="a")

    with pytest.raises(RuntimeError, match="engine refused a"):
        push(client, _params())

    assert ("close",) not in engine.log
    assert client._sender is None and client._send_error is None


def test_an_update_opened_before_the_push_is_joined_by_it_not_opened_twice(server, served_client):
    """A trainer opens the update when its optimizer step starts; the push that scopes and sends after it joins that
    open instead of pausing the engine a second time."""
    served_client.open_early()
    server.wait_for_request("POST /start_weight_update", timeout=_WAIT_S)

    served_client.scope_co_load_groups(["model.layers.0.mlp"])
    push(served_client, [("a", torch.zeros(4, dtype=torch.bfloat16))])

    assert server.count("POST /pause") == 1 and server.count("POST /start_weight_update") == 1
    assert server.count("POST /update_weights") == 1
    assert not server.paused and not server.update_open


def test_the_online_trainer_opens_the_update_at_the_optimizer_step_on_the_main_process_only():
    opened = []
    client = SimpleNamespace(open_early=lambda: opened.append(True))
    for main, expected in ((True, [True]), (False, [])):
        opened.clear()
        trainer = SimpleNamespace(
            accelerator=SimpleNamespace(is_main_process=main), vllm_generation=SimpleNamespace(vllm_client=client)
        )
        _OpenPushAtOptimizerStep(trainer).on_pre_optimizer_step(None, None, None)
        assert opened == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
