"""Test-only device and model inputs for verification with the built-in mock engine."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from tools import check, fixtures, verify_judge, verify_probe
from tools import verify_hardware as hw
from tools.verify_files import mock_host, require

if TYPE_CHECKING:
    from tools.verify import Plan


def enabled(inputs: check.Rec) -> bool:
    """Require the same explicit test port in the worker environment and the pinned plan."""
    port = inputs.get("mock_port")
    require(os.getenv("C0VEN_TEST_MOCK_PORT") == port, "mock verification mode changed")
    require(port is not None or "C0VEN_TEST_MOCK_HOST" not in os.environ, "mock host requires mock verification")
    return port is not None


def command(tree: Path, tokenizer: Path, port: int, config: str = "deployed") -> list[str]:
    """Start the real frontend with the mock backend's step delays and no model file."""
    return [
        str(tree / ".venv/bin/python"),
        "-m",
        "frontend",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--engine-backend",
        "mock",
        "--engine-arg=--realtime",
        *(["--engine-arg=--fixed-work"] if config == "fixed" else []),
        "--slots",
        "4",
        "--context",
        "4096",
        "--tokenizer",
        str(tokenizer),
        "--chat-template",
        str(tokenizer.with_suffix(".jinja")),
    ]


class MockCheck(check.Check):
    """Use the same request scheduler, HTTP client, evidence writer and guards on short mock streams."""

    quick_limit = 32
    mock_backend = True

    def _pages_out(self) -> int:
        return mock_host()[0]

    def _available_gib(self) -> float:
        return mock_host()[1]

    def write(self, rec: check.Rec) -> None:
        super().write({**rec, "simulated": True})

    def ctest(self, name: str, args: Sequence[str], *, extra_env: dict[str, str] | None = None) -> str:
        # Even an interrupted suite can leave a readable test log.
        self.write({"note": "mock suite", "suite": name})
        # Keep the fixture's marker in the text log even for passing tests.
        return super().ctest(name, [*args, "--verbose"], extra_env=extra_env)

    def command(self, arm: str, config: str) -> list[str]:
        return command(self.tree(arm), self.args.model, self.args.port, config)

    def fingerprint(self) -> check.Rec:
        return {"mem_avail_gib": self._available_gib(), "swap_used_gib": 0, "cpu_busy": 0}

    def preflight(self, digests: fixtures.Digests | None = None) -> None:
        self.impact, paired = verify_judge.impact(self.a, self.b, mock=True)
        self.paired = tuple(paired)
        self.encoder_cases = ["img8"]
        self.input_digests = digests or fixtures.Digests()


def observe(plan: Plan) -> hw.Eligibility:
    """Size both mock arms with the committed tensor table and the mock's two virtual cards."""
    from engine.api.mock import CARD_MEMORY  # noqa: PLC0415
    from engine.memory_plan import GIB, MIB, PlanOptions  # noqa: PLC0415
    from engine.models.qwen4exp import setup  # noqa: PLC0415

    cards = tuple(hw.Card(f"mock-{i}", i, 0x8086, "20.1.0", CARD_MEMORY, True, False) for i in range(2))
    inventory = hw.Inventory(verify_probe.host_identity(), "mock", "mock", None, cards)
    target = hw.resolve(plan, inventory)
    ram = hw.Resources((CARD_MEMORY,) * 2, 256 * GIB, 256 * GIB, 256 * GIB, 0, 2 * MIB)
    options = PlanOptions(cards=2, slots=4, context=4096, card_vram=(CARD_MEMORY,) * 2, usable_vram=CARD_MEMORY)
    _, memory = setup.open_config(None, options)
    return hw.Eligibility(plan.plan_id, target, None, ram, memory, memory, (("deployed", memory, memory),))
