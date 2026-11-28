"""The engine as PlumCraft sees it. The golden catalogue catches a renamed port, which would break
saved workflows: when a change is meant, `UPDATE_GOLDEN=1 uv run pytest` rewrites it."""

import json
import os
from pathlib import Path

from plumcraft_engine.cli import Local, hello
from plumcraft_engine.conformance import Run

from opencv_engine import OpencvEngine

GOLDEN = Path(__file__).parent / "golden" / "schema.json"


def test_the_catalogue_matches_the_golden(engine):
    schema = engine.schema()
    got = {"wire_types": schema["wire_types"], "nodes": schema["nodes"]}
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=2, sort_keys=True) + "\n")
    assert got == json.loads(GOLDEN.read_text("utf-8"))


def test_the_demo_runs_every_node(demo):
    conn = Local(OpencvEngine)
    try:
        states = Run(conn, demo, "demo").states()
    finally:
        conn.close()
    assert states == {n: "done" for n in demo["nodes"]}


def test_the_cartoon_group_is_the_cartoon_node_in_steps(engine):
    """`examples/cartoon.json`: every node runs, and its steps, followed by hand with the values in
    the file, look like the Cartoon node: close, not equal, as it works in floats and the node in 8 bits."""
    graph = json.loads((Path(__file__).parents[1] / "examples" / "cartoon.json").read_text("utf-8"))
    conn = Local(OpencvEngine)
    try:
        assert Run(conn, graph, "cartoon").states() == {n: "done" for n in graph["nodes"]}
    finally:
        conn.close()
    v = {n: d.get("values", {}) for n, d in graph["nodes"].items()}
    source = engine.test_picture(v["source"]["width"], v["source"]["height"])
    flat = engine.pyramid_down(engine.pyramid_down(source))
    for n in ("smooth1", "smooth2", "smooth3"):
        flat = engine.bilateral(flat, v[n]["diameter"], v[n]["sigma_colour"], v[n]["sigma_space"])
    flat = engine.pyramid_up(engine.pyramid_up(flat))
    lines = engine.adaptive_threshold(engine.median_blur(engine.to_grey(source), v["median"]["size"]), v["lines"]["size"], v["lines"]["offset"], False)
    steps = engine.bitwise(flat, flat, "and", lines)
    node = engine.cartoon(source, 2, 3, v["lines"]["size"])
    assert steps.shape == node.shape
    assert abs(steps - node).mean() < 0.05, abs(steps - node).mean()


def test_the_acknowledgements_list_what_it_is_built_from():
    """The editor's Acknowledgements window: hello offers the capability, and the operation answers
    the licences of the SDK, of what the engine is built from, and of what those require."""
    conn = Local(OpencvEngine)
    try:
        assert "acknowledgements" in hello(conn)["caps"]
        ack = conn.call("acknowledgements", {})
    finally:
        conn.close()
    names = {p["name"].lower() for g in ack["groups"] for p in g["packages"]}
    assert {"plumcraft-engine", "opencv-python-headless", "numpy"} <= names
    assert all(g["licence"] and g["text"].strip() for g in ack["groups"])


def _opencl(value):
    """What a fresh process does with OPENCV_ENGINE_OPENCL set to `value` (None: not set)."""
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "OPENCV_ENGINE_OPENCL"}
    if value is not None:
        env["OPENCV_ENGINE_OPENCL"] = value
    code = "import cv2, opencv_engine as e; print(cv2.ocl.haveOpenCL(), cv2.ocl.useOpenCL(), e.OPENCL, e.OpencvEngine.salt)"
    have, use, flag, salt = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()
    return have == "True", use == "True", flag == "True", salt


def test_opencl_is_off_unless_the_environment_asks_for_it():
    for value in (None, "", "0", "no", "nonsense"):
        _, use, flag, salt = _opencl(value)
        assert (use, flag, salt) == (False, False, "None"), value


def test_opencl_asked_for_is_used_where_there_is_one_and_gets_its_own_memo():
    have, use, flag, salt = _opencl("1")
    assert use == flag == have
    assert (salt == "None") != have and (not have or salt.endswith("+opencl"))
