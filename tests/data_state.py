"""Installation state of the data root, for the tests that read stored data.

The data archives carry a manifest in the data root (pack_data.py):

    MANIFEST.full.json      the complete data root (not part of the data record)
    MANIFEST.results.json   the item `results` of the data record: the inputs of analysis/make_figures.py, the result
                            records and the summary tables
    MANIFEST.dataset.json, MANIFEST.readouts.json   the other two items of the record; they do not change the state

    {"format": 1, "archive": "full" | "results" | ..., "n_files": N, "total_bytes": B,
     "files": {"<path relative to the data root>": {"bytes": n, "sha256": "..."}, ...}}

Three states follow (``data_state``):

    "full"      MANIFEST.full.json is present. Every data check runs, and a missing file is a failure.
    "results"   MANIFEST.results.json is present and MANIFEST.full.json is not. The checks that the item `results`
                supports run; the checks that need the complete data root are skipped.
    "none"      no manifest (no data, or a data root generated with the pipeline). A check runs if the folder it
                reads exists and is skipped otherwise.

``check_status`` applies these rules to one check, and ``manifest_problems`` compares a data root with its manifest
(existence and size of every listed file; the hashes are not recomputed here).
"""
import json
from pathlib import Path

MANIFESTS = {"full": "MANIFEST.full.json", "results": "MANIFEST.results.json"}


def data_state(root):
    """'full', 'results' or 'none' (see the module docstring)."""
    root = Path(root)
    for state in ("full", "results"):
        if (root / MANIFESTS[state]).is_file():
            return state
    return "none"


def present_manifests(root):
    """Archive types whose manifest is in the data root."""
    return [state for state in ("full", "results") if (Path(root) / MANIFESTS[state]).is_file()]


def check_status(root, folder, results=False):
    """Whether a data check runs: (run, reason of the skip).

    folder:  path relative to the data root that the check reads (used when there is no manifest)
    results: True if the item `results` of the data record contains everything the check reads
    """
    root, state = Path(root), data_state(root)
    if state == "full":
        return True, ""
    if state == "results":
        if results:
            return True, ""
        return False, f"needs the complete data root (the data root has {MANIFESTS['results']} only)"
    if (root / folder).exists():
        return True, ""
    return False, f"no data: {folder} is not in the data root"


def manifest_problems(root, archive):
    """Differences between the data root and its manifest of type ``archive``: a list of messages, empty if every
    listed file exists with the listed size and the header of the manifest is consistent with its file list."""
    root = Path(root)
    path = root / MANIFESTS[archive]
    try:
        man = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return [f"{path.name}: cannot be read ({e})"]
    if not isinstance(man, dict) or not isinstance(man.get("files"), dict):
        return [f"{path.name}: no file list"]
    out = []
    files = man["files"]
    if man.get("format") != 1:
        out.append(f"{path.name}: format {man.get('format')!r}, expected 1")
    if man.get("archive") != archive:
        out.append(f"{path.name}: archive {man.get('archive')!r}, expected {archive!r}")
    if not files:
        out.append(f"{path.name}: empty file list")
    if man.get("n_files") != len(files):
        out.append(f"{path.name}: n_files {man.get('n_files')!r}, but {len(files)} files are listed")
    try:
        listed = sum(int(v["bytes"]) for v in files.values())
    except (KeyError, TypeError, ValueError):
        return out + [f"{path.name}: an entry of the file list has no size"]
    if man.get("total_bytes") != listed:
        out.append(f"{path.name}: total_bytes {man.get('total_bytes')!r}, but the listed sizes add up to {listed}")
    for rel, v in files.items():
        f = root / rel
        if not f.is_file():
            out.append(f"missing: {rel}")
        elif f.stat().st_size != int(v["bytes"]):
            out.append(f"size: {rel} has {f.stat().st_size} bytes, {int(v['bytes'])} listed")
    return out
