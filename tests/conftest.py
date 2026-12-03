"""Pytest session fixtures ensuring `_example_demo` rune sprites exist out of the box."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def ensure_example_demo_glyphs() -> None:
    demo_dir = REPO_ROOT / "packs" / "_example_demo"
    marker = demo_dir / "glyphs" / "lower_a.png"
    if marker.is_file():
        return
    gen_script = demo_dir / "generate_glyphs.py"
    if not gen_script.is_file():
        return
    spec = importlib.util.spec_from_file_location("example_demo_generate_glyphs", gen_script)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.generate_demo_glyphs(demo_dir)
