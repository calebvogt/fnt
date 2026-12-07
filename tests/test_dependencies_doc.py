"""The Dependencies page (docs/dependencies.md) must name every package pyproject.toml installs, so it never falls
behind when a dependency is added."""
import os
import re
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the name pip knows a package by, where the page gives it a different one
SHOWN_AS = {"sam-2": "SAM 2", "opencv-python": "OpenCV", "torch": "PyTorch", "ultralytics": "Ultralytics YOLO",
            "pyserial": "pySerial", "pyyaml": "PyYAML", "fnt": None}


def _names(reqs):
    for r in reqs:
        name = re.split(r"[\s<>=!;@\[]", r.strip(), maxsplit=1)[0]
        if name:
            yield name


def test_every_dependency_is_on_the_page():
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    reqs = list(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        reqs += extra
    with open(os.path.join(ROOT, "docs", "dependencies.md"), encoding="utf-8") as f:
        page = f.read().lower()
    missing = []
    for name in set(_names(reqs)):
        shown = SHOWN_AS.get(name.lower(), name)
        if shown is not None and shown.lower() not in page:
            missing.append(name)
    assert not missing, f"add these to docs/dependencies.md: {sorted(missing)}"


def test_the_page_is_in_the_docs_menu():
    with open(os.path.join(ROOT, "mkdocs.yml"), encoding="utf-8") as f:
        assert "dependencies.md" in f.read()
