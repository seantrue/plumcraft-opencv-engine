# AI Contributions — opencv-engine

*About AI slop.* Yes, a machine wrote nearly all of this, and it was happy to. Call it instant ramen: fast, cheap, genuinely edible, and nobody should pretend it simmered all afternoon. The honest answer isn't a claim about quality; it's the record below: what the maintainer asked for, what the model wrote, what it got wrong, and what the test suite and the conformance run caught rather than luck. Defects in AI-written code go here in the same detail as the wins. Bon appétit, but mind the sodium content.

Tracks what AI helpers contributed to opencv-engine versus the human maintainer.

## Human maintainer

Direction: an OpenCV engine for PlumCraft, as a separate process. The maintainer's decision on 2026-11-01 was to give it a private GitHub repository.

## Contributions

### 2026-11-28 — Example graphs are .plum; SDK 0.3.1 (Claude Opus 5.5)

**What the maintainer asked for:** "Make .plum the default file extension for all graphs" and "fix the example graphs". Graph files keep their JSON content; only the name changes. SDK 0.3.1's `register` looks for `examples/demo.plum` first (0.3.0 knew only `demo.json`), which is why the engines waited for it.

**What the AI did:** Renamed the two example graphs with `git mv`, `examples/demo.json` and `examples/cartoon.json`, to `.plum`. The Cartoon node's description names `examples/cartoon.plum` now, so the golden catalogue (`tests/golden/schema.json`) was regenerated; that one line is its only change. `tests/test_engine.py` reads `cartoon.plum`. The SDK bound becomes `plumcraft-engine>=0.3.1,<0.4` (`pyproject.toml`, the README, `uv.lock`), and the engine's version goes from 0.1.0 to 0.1.1, since the wheel carries the examples. References updated in the manifest's and `[tool.plumcraft]`'s `demo`, `scripts/run`, the two PyCharm "Run demo" configurations, `tests/conftest.py` and the README (~15 lines in all). No `.json` fallback here: the SDK has one. Older entries below still say `demo.json`; they describe what was true then.

**Checked** (fresh scratch store, `COMMONKIT_HASH=b3`): before, 53 passed on origin/main; after, 53 passed (the golden test failed until regenerated, as it should for a changed description); `ruff check` and `ruff format --check` clean; `plumcraft-engine check` 14 of 14 cases; `scripts/run` runs the demo to done. The wheel was built, installed into a scratch environment, and its `register --folder <scratch>` wrote a manifest whose `demo` is the packaged `demo.plum`. Not run: the editor, `plumcraft conform`, Windows.

### 2026-11-28 — OpenCL by an environment variable (Claude Fable 5.2)

The maintainer had tried turning OpenCL on wherever a machine has it, uncommitted, and on being told that results could then differ between machines under one memo key, said: "Make the OpenCL usage depend on an environment variable". `OPENCV_ENGINE_OPENCL` (1, true, yes or on) turns it on where there is one; unset, it is off as before. With it on, the memo salt gains `+opencl`, the AI's addition, so a result made on a GPU is never served as one made without (~10 LOC in `__init__.py`, two tests that start a fresh process each way, a README section). Checked on a Mac, which has OpenCL; no machine without OpenCL was tried, and whether any node's pixels do differ with it on was not measured.

### 2026-11-28 — On the released SDK 0.3 (PlumCraft 0.8.0), with acknowledgements (Claude Opus 5.5)

**What the maintainer asked for:** "External engines (opencv, for instance) need to be brought up to date with the new engine spec." Then: "fix b181, then FR7". How far each engine should go was not settled; the controlling session read it as: the released SDK, the tests and conformance passing on it, and what the spec now asks of an engine where it is small, with anything larger written up as a proposal.

**What the AI did:**
- `pyproject.toml`, `uv.lock`: `plumcraft-engine>=0.3,<0.4` from PyPI, in place of the git pin to PlumCraft `34f6aea` (SDK 0.2.0); `pyuncommonkit` 0.2.0 to 0.3.0. Releases only, no git or path source.
- `src/opencv_engine/__init__.py` (+3): `acknowledgements = ("plumcraft-engine", "opencv-python-headless")`, so the engine answers the `acknowledgements` operation and the editor's Acknowledgements window lists OpenCV (with the third-party licences its wheel bundles, 180 Ki characters), NumPy, Pillow, blake3, pyuncommonkit and the SDK.
- `tests/test_engine.py` (+15): hello offers `acknowledgements`, and the operation names the SDK, OpenCV and NumPy, each group with a licence and a text.
- `tests/golden/schema.json` (+29, regenerated): SDK 0.3 adds the building block `seq.flatten` (Flatten, for nested lists); nothing else in the catalogue moved.
- From a fresh `plumcraft-engine new` (SDK 0.3.0): `scripts/serve` and the PyCharm "Serve (HTTP 7311)" configuration now pass `--token-file .engine-token` (~4 LOC), and the README says so (+5 −2); `tests/conftest.py` anchors the demo's relative paths as the editor does (+5 −2); `__main__.py`'s docstring and `_plumcraft.sh`'s message as generated now.
- **Capabilities, per the spec's 0.8.0 additions:** `acknowledgements` taken up (above). `lists.nested` and `view.derive` come free from the SDK host, which lists both for every engine. `output.save.question` comes free too: the SDK's PNG and JPEG formats ask about an ARRAY not shaped like a picture, and this engine's results are ARRAYs.

**Defects found:** `scripts/serve`, the README and the PyCharm configuration served HTTP with no token and said "no token", which the SDK already refused at the old pin (`an HTTP engine needs a token`); the script couldn't have started the engine. Caught by comparing with a freshly generated engine, then running the old command.

**Checked** (fresh scratch store each run, `COMMONKIT_HASH=b3`): before any change, 50 passed on the old pin; after, `uv run pytest` 51 passed, `ruff check` and `ruff format --check` clean; `scripts/conform`: `plumcraft-engine check` 14 of 14 cases, and `plumcraft conform` (a PlumCraft release build from 2026-11-25) 18 of 18. The new test failed before the attribute was added (checked on atlas-engine, the same test). `scripts/serve` was started once with the token and answered `acknowledgements` over HTTP (checked on atlas-engine). Not run: the editor, Windows.

### 2026-11-13 — The SDK pin moved to PlumCraft 0.7.0: commonkit's hash switch (Claude Opus 5.5)

**What the maintainer asked for:** the commonkit hash facade, layer 3 (plum `docs/plans/2026-11-12-commonkit-hash-facade.md` §3.8, the maintainer's D23 1a): move the PlumCraft dependents onto the release that hashes through commonkit's facade, so every handle is in one algorithm, chosen by commonkit's `HASH` (the store's `.policy.json`, then `COMMONKIT_HASH`, then `b3`).

**What the AI did:**
- `pyproject.toml` (1+1 lines): the SDK's `rev` moves from `81dd28f` to `34f6aea`, the commit tagged `plumcraft-v0.7.0`. `uv.lock` (+99 −6): `plumcraft-engine` 0.2.0, `pyuncommonkit` 0.2.0 and `blake3` 1.0.11.
- `tests/test_hash.py` (85 lines, the same in the three engines): under md5 and then b3, each in a child process with a fresh `COMMONKIT_STORE_ROOT`, `COMMONKIT_HASH` and `COMMONKIT_MARK_DIR`, the engine's hello reports exactly `[algo]`, commonkit's stderr line names the algorithm and its source, every handle the demo returns and an array published through the SDK's data plane are `<algo>:` with the algorithm's length, and no `shm_*` marker is left.

The engine has no hashing of its own: every handle comes from the SDK.

**Tests failed before the code:** at `81dd28f` the test fails in the child with `KeyError: 'algos'` (the old hello has no `data.algos`); checked on opencv-engine.

**Checked** (through plum's `hf2_env.py`, a fresh store per run): `uv run pytest` under md5 and under b3 (50 passed each), and `scripts/conform` under both with PlumCraft 0.7.0's `plumcraft` binary on `PLUMCRAFT_BIN` (the Python half and 18 of 18 Rust-side cases); `ruff check` and `ruff format --check`. No marker but `.started` in any run.

**Defects in AI-written code:** the first draft of the test published its array with no inline budget and no shared store, which the SDK refuses; caught by running it.

### 2026-11-04 — The SDK pin moved to PlumCraft's Windows support (Claude Opus 5.5)

The maintainer installed this engine from PlumCraft's editor on Windows. It registered and appeared, then died on start: `module 'socket' has no attribute 'AF_UNIX'`. The SDK was pinned to PlumCraft `3995cb7`, from before PlumCraft ran on Windows, and Windows Python has no Unix sockets. The maintainer: "bump the engine pins".

The AI moved the pin to PlumCraft `81dd28f` (`main`, merging PR #19, "PlumCraft on Windows"). There the SDK also reads a `tcp:127.0.0.1:<port>` locator, which the host offers on Windows. `uv.lock` was regenerated. `scripts/check` passes: ruff, format, and 48 tests on macOS.

The same SDK had already been tried on Windows: on `win11-dev`, with the installed OpenCV engine's SDK swapped for the checkout. A fresh install there with this pin hasn't been tried.

### 2026-11-03 — Published, with `register` (Claude Opus 5.5)

The maintainer: "Let's get the python engines (duckdb, opencv, ?) into one or more public repos". They chose one repo per engine, named `plumcraft-<name>-engine`, and the SDK pinned to PlumCraft's pushed `headless-write-files` commit until a release.

The AI:

- pinned the SDK to that commit over https, in place of a path on the maintainer's machine;
- added the MIT and Apache 2.0 licences, PlumCraft's;
- put `examples/` in the wheel, so `register` finds the demo;
- wrote the Install section: `uv tool install git+…`, then `<engine> register`.

The tests and ruff passed against the SDK fetched from GitHub.

### 2026-11-01 — First commit (Claude Opus 5.5)

The code predates this entry: it was built in earlier AI sessions, which recorded it in PlumCraft's own notes, and it had never been committed. This commit took it as it stood, and changed one thing: `pyproject.toml` and `uv.lock` named PlumCraft's Python SDK by the absolute path `/Users/seant/workspace/plumcraft/python`, which works on one machine; it is now `../plumcraft/python`. `.idea/` was left out.

Checked: `uv run pytest`, 48 passed; ruff clean; a scan for keys and passwords found none.
