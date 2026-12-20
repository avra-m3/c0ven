"""Saved device observations and the public boundary, without probing a host."""

import json
from pathlib import Path

import pytest

from tools.check_coverage import Coverage, Outcome, Suite
from tools.check_devices import Device, Devices, device_evidence, read_devices
from tools.check_evidence import Diagnostic, read_evidence
from tools.check_metrics import Comparison, Delta, Metrics
from tools.check_public import public_view


@pytest.mark.parametrize("version", ["192.168.1.", "192.168.1", "192.168.1.2", "10.0.0.1", "10.0.0001.2"])
def test_runtime_rejects_address_like_values(version: str):
    assert public_view(Devices(runtime_version=version))["runtime_version"] is None


def test_one_visible_card():
    data = device_evidence(
        {
            "requested": [3],
            "devices": [
                {
                    "ordinal": 3,
                    "ip": "20.1.0",
                    "usable_gib": 11.75,
                    "free_gib": 0,
                    "kernel_target": "bmg-g21",
                    "kernel_path": "aot",
                }
            ],
            "affinity_mask": "3",
            "runtime_version": "1.2.3",
            "driver_version": "4.5",
        }
    )
    assert data == Devices(
        (Device(3, "Xe2", "20.1.0", None, 11.75, 0, "bmg-g21", "aot"),),
        (3,),
        1,
        None,
        "4.5",
        "1.2.3",
        "3",
    )
    assert data.missing == ("opened_count", "observed[0].capacity_gib", "observed[0].exchange")


@pytest.mark.parametrize("exchange", ["peer", "host-staged"])
def test_ordered_pair(exchange: str):
    data = device_evidence(
        {
            "requested": [2, 0],
            "devices": [
                {"ordinal": 2, "ip": "12.56.5", "usable_gib": 8, "exchange": exchange},
                {"ordinal": 0, "ip": "12.55.8", "usable_gib": 16, "exchange": exchange},
            ],
        }
    )
    assert data.requested == (2, 0)
    assert data.requested_count == data.observed_count == 2
    assert data.observed is not None
    assert [(c.ordinal, c.family, c.usable_gib, c.exchange) for c in data.observed] == [
        (2, "Xe-HPG", 8, exchange),
        (0, "Xe-HPG", 16, exchange),
    ]


def test_legacy_snapshots_stay_separate(tmp_path: Path):
    (tmp_path / "host.json").write_text(
        json.dumps(
            {
                "before": {"card1_free_gib": 1.5, "card0_free_gib": 0},
                "after": {"requested_count": 2, "card0_free_gib": 3, "card1_free_gib": None},
            }
        )
    )
    before, after = read_devices(read_evidence(tmp_path).sources[0])
    assert before.phase == "before"
    assert before.devices.observed == (Device(0, free_gib=0), Device(1, free_gib=1.5))
    assert before.devices.requested_count is None
    assert after.phase == "after"
    assert after.devices.observed == (Device(0, free_gib=3),)
    assert after.devices.observed_count == 1
    assert "observed[1]" in after.devices.missing
    single = device_evidence({"card1_free_gib": 2})
    assert single.observed == (Device(1, free_gib=2),)
    assert "observed[1]" not in single.missing


@pytest.mark.parametrize("row", [{"uuid": "x", "pci": "0000:03:00.0"}, {"ordinal": "0"}, None, "invalid", {}])
def test_unreadable_device_keeps_its_position(tmp_path: Path, row: object):
    data = {"requested": [0, 1], "devices": [{"ordinal": 0, "ip": "20.1.0"}, row]}
    (tmp_path / "host.json").write_text(json.dumps(data))
    (snapshot,) = read_devices(read_evidence(tmp_path).sources[0])
    assert snapshot.problem == "unreadable device row"
    assert snapshot.devices.unreadable_rows == (1,)
    assert snapshot.devices.observed == (Device(0, "Xe2", "20.1.0"), Device())
    assert snapshot.devices.observed_count == 2
    assert "observed[1]" not in snapshot.devices.missing
    assert "observed[1].ordinal" in snapshot.devices.missing
    assert public_view(snapshot.devices)["observed_count"] == 2


def test_public_memory_classes_use_only_reported_capacity():
    sizes = (None, 0, 6.5, 8, 8.1, 12, 14, 20, 32, 40, 48, 49, 3735928559)
    devices = Devices(tuple(Device(capacity_gib=size, usable_gib=4) for size in sizes))
    view = public_view(devices)
    assert [card["memory_class_gib"] for card in view["devices"]] == [
        None,
        None,
        8,
        8,
        12,
        12,
        16,
        24,
        32,
        48,
        48,
        None,
        None,
    ]
    assert "3735928559" not in json.dumps(view)


def test_unknown_and_zero():
    assert device_evidence({}).observed_count is None
    assert device_evidence({"devices": []}).observed_count == 0
    assert device_evidence({"cards": "2", "card0_free_gib": False}).observed is None
    assert device_evidence({"devices": [{"ordinal": 0, "usable_gib": 0, "free_gib": -1}]}).observed == (
        Device(0, usable_gib=0),
    )
    visible = device_evidence({"requested": "auto", "card0_free_gib": 1, "card1_free_gib": 2, "card2_free_gib": 3})
    assert visible.requested == "auto"
    assert visible.requested_count is None
    assert visible.observed == (Device(0, free_gib=1), Device(1, free_gib=2), Device(2, free_gib=3))


def test_fit_reports_visible_and_opened(tmp_path: Path):
    host = "Example,15.88GiB,IP_20.2.0,8_Xe_cores,PCIe_4.0_x8"
    (tmp_path / "metrics-example.json").write_text(
        json.dumps(
            {
                "before": {
                    "engine": {
                        "cards": "1",
                        "version": "9.9.9",
                        "arch": "model",
                        "fit_card0": f"{host}/10.00GiB/-",
                        "fit_card1": f"{host}/unused/-",
                    }
                },
                "after": None,
            }
        )
    )
    (tmp_path / "server-example.log").write_text(
        "engine.native core open: 1 card(s), 2 experts per layer\n"
        f"engine:   card 0      {host} / 10.00GiB / -\n"
        "engine:   card 0 copy from host memory    - / - / 1.00GB/s\n"
    )
    metrics, missing, startup = read_devices(read_evidence(tmp_path).sources[0])
    assert metrics.devices == Devices(
        (
            Device(0, "Xe2", "20.2.0", 15.88, 10),
            Device(1, "Xe2", "20.2.0", 15.88),
        ),
        opened_count=1,
    )
    assert missing.problem == "unexpected shape"
    assert startup.devices == Devices((Device(0, "Xe2", "20.2.0", 15.88, 10),), opened_count=1)


def test_per_leg_files_are_read(tmp_path: Path):
    (tmp_path / "host-02.json").write_text(
        json.dumps({"requested": "auto", "requested_count": 1, "before": {"cards": "1"}, "after": {"cards": "1"}})
    )
    (tmp_path / "metrics-02-short.json").write_text(
        json.dumps({"before": {"engine": {"cards": "1"}}, "after": {"engine": {"cards": "1"}}})
    )
    host_before, host_after, metrics_before, metrics_after = read_devices(read_evidence(tmp_path).sources[0])
    assert host_before.file.name == "host-02.json"
    assert host_before.phase == "before"
    assert host_before.devices.requested_count == 1
    assert host_after.phase == "after"
    assert metrics_before.file.name == "metrics-02-short.json"
    assert metrics_before.devices.opened_count == 1
    assert metrics_after.phase == "after"


def test_explicit_exchange_and_request(tmp_path: Path):
    (tmp_path / "host.json").write_text('{"requested":[0,1],"before":{"card0_free_gib":0}}')
    (tmp_path / "server-test.log").write_text(
        "engine: peer access disabled by ENGINE_NO_P2P; exchanges go through host memory\n"
        "engine.native core open: 2 card(s), 4 experts per layer\n"
        "engine:   card 0  Example,8.00GiB,IP_12.55.8,8_Xe_cores,- / 8.00GiB / -\n"
        "engine:   card 1  Example,8.00GiB,IP_12.55.8,8_Xe_cores,- / 8.00GiB / -\n"
    )
    host, startup = read_devices(read_evidence(tmp_path).sources[0])
    assert host.devices.requested_count == 2
    assert host.devices.observed_count == 1
    assert [card.exchange for card in startup.devices.observed or ()] == ["host-staged", "host-staged"]


def test_public_allowlist():
    private = [
        "hidden-node.invalid",
        "0000:03:00.0",
        "12345678-1234-1234-1234-123456789abc",
        "/home/someuser/path",
        "someone@example.invalid",
        "token_xxxxxxxxxxxx",
        "a" * 64,
    ]
    secret = " ".join(private)
    path = Path(private[3])
    devices = device_evidence(
        {
            "requested": [3, 1],
            "runtime_version": "1.2.3456.7",
            "driver_version": secret,
            "affinity_mask": secret,
            "label": secret,
            "host_hash": secret,
            "devices": [
                {
                    "ordinal": 3,
                    "family": "Xe2",
                    "capacity_gib": 15.87,
                    "free_gib": 3.14,
                    "kernel_path": "aot",
                    "kernel_target": secret,
                    "exchange": "peer",
                },
                {"ordinal": 1, "family": secret, "kernel_path": secret, "exchange": secret, "ip": secret},
            ],
        }
    )
    coverage = Coverage(
        {secret: Suite(path, None, "failed", {secret: Outcome("failed", (5,), secret, path)})},
        {secret: Outcome("omitted", reason=secret)},
        secret,
    )
    metrics = Metrics(
        Comparison({}, {"decode": Delta(-10, "higher", secret), secret: Delta(1, "lower", None)}),
        {(secret, secret, secret): {secret: 1}},
        {},
        {},
    )
    view = public_view(
        devices,
        coverage,
        metrics,
        [
            Diagnostic("failed process"),
            {"error": {"notes": [secret], "tool_output": {"path": secret}}},
            secret,
        ],
    )
    serialized = json.dumps(view)
    for marker in private:
        assert marker not in serialized
    assert view == {
        "observed_count": 2,
        "requested_count": 2,
        "opened_count": None,
        "runtime_version": "1.2.3456.7",
        "devices": [
            {"family": "Xe2", "memory_class_gib": 16, "kernel_path": "aot", "exchange": "peer"},
            {"family": None, "memory_class_gib": None, "kernel_path": None, "exchange": None},
        ],
        "diagnostics": ["failed_process", "other", "other"],
        "coverage": {"suites": {"failed": 1}, "outcomes": {"failed": 1, "omitted": 1}, "reasons": ["other", "other"]},
        "deltas": {"decode": {"percent": -10, "reason": "other"}},
    }
    assert public_view(Devices(runtime_version=f"1.2.3 {secret}"))["runtime_version"] is None
