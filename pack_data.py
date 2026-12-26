"""Pack the data root into the items of the data record of the paper, and verify an extracted copy.

    python pack_data.py results  [--data-root DIR] [--out DIR]   # writes cae_rfqrc_results.zip
    python pack_data.py dataset  [--data-root DIR] [--out DIR]   # writes cae_rfqrc_ks_dataset.zip
    python pack_data.py readouts [--data-root DIR] [--out DIR]   # writes cae_rfqrc_readouts.zip
    python pack_data.py full     [--data-root DIR] [--out DIR]   # writes cae_rfqrc_data_full.tar (not in the record)
    python pack_data.py verify   [--data-root DIR]               # checks a data root against its manifest(s)

The data record has three archives (ITEMS below) and the file data_record/README.md, which describes them. Each
archive holds this README and the LICENSE of the repository:
    results    the stored results that analysis/make_figures.py reads, the intermediate files of the analysis scripts,
               the result records and the summary tables of every numerical test, and the folder postprocessing/,
               which holds the figure script and the modules that it imports;
    dataset    the solutions of the Kuramoto-Sivashinsky equation for training, validation and testing;
    readouts   the trained readout matrices of every task.
`full` packs the whole data root, which the pipeline and the analysis scripts regenerate; it is not part of the
record. The data root is $CAE_QESN_DATA or <repository>/data, as in pipeline/config.py. It is only read.

Every member of an item is stored under cae-rfqrc-data/, with the data under cae-rfqrc-data/data/, so that the three
items extract into one folder. Each item lists its data files with their sizes and SHA-256 digests in
data/MANIFEST.<item>.json, and `verify` checks an extracted data root against the manifests it contains (existence,
size, digest).

The archives hold the scientific content only (left_out, archived_bytes):
  - run logs, console outputs, lock and temporary files, the per-machine timing cache of pipeline/estimate.py, hidden
    and operating-system files, and one output of a script that is not part of this code are left out;
  - in the JSON records with an `environment` entry (frozen configurations, task results), the keys that identify the
    machine and the working copy (host, git_commit, git_dirty) are removed from the archived copy;
  - the dates of the calculations are removed from the archived copy (`finished` of the task results, `created` of the
    frozen configurations and of the description of the data);
  - an entry of the records of analysis/latent_lyapunov_exact.py that an earlier version of the script wrote and that
    no script reads (`physical_fixed_mean`) is removed;
  - in analysis/shot_noise*.json, the number of samples of the exact probabilities is archived as `null` in place of
    the token `Infinity`, which is not valid JSON; the scripts read both;
  - everything else is kept as stored: parameters, seeds, results, hashes and software versions;
  - the record leaves out the summary tables and reports that the present code does not write (STALE);
  - anything that is not a regular file is refused;
  - members are sorted and carry a fixed date and no owner or extended attribute, so that the same data give the same
    archive, byte for byte.
"""
import argparse
import collections
import fnmatch
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent
RECORD = "cae-rfqrc-data"                            # folder of every member of the items of the record
TOP = "data"                                         # folder of the data in the archives
PAPER = "experiments/paper_v2"                       # tests A-D
SCALE = "experiments/scale_leak"                     # test S
PAPER_CACHE = "cache/pipeline_data_5cd27cd0cc8c"     # data of the paper
DESCRIPTION = [f"{PAPER_CACHE}/meta.json", f"{PAPER_CACHE}/data_key.json", f"{PAPER_CACHE}/traj_means.json"]
ITEMS = {                                            # patterns relative to the data root
    "results": [
        "analysis/field_window.npz", "analysis/cae_recon.json", "analysis/feature_spectrum.npz",
        "analysis/forecast_best.npz", "analysis/forecast_best_windows.json", "analysis/horizon_cap_summary.json",
        "analysis/horizon_cap_testB.csv", "analysis/horizon_cap_testB_per_readout.csv",
        "analysis/input_scale_table.csv", "analysis/l12_ridge_q12_s0.json", "analysis/longterm_stats.npz",
        "analysis/shot_noise.json", "analysis/shot_noise_vpt_capped.json",
        "analysis/latent_les/*.json", "analysis/latent_les/*.npz",
        "analysis/topk_directions/topk_directions.jsonl", "analysis/topk_directions/topk_spec_*.npz",
        *DESCRIPTION, f"{PAPER_CACHE}/ks_les.npz", f"{PAPER_CACHE}/ks_les_fixed_mean.npz",
        f"{PAPER_CACHE}/window_horizons_test.npz", f"{PAPER_CACHE}/latent*/lt_reference_v2.npz",
        f"{PAPER}/config.json", f"{PAPER}/tasks/*/result.json", f"{PAPER}/summary/stage_*.csv",
        f"{PAPER}/summary/gated/*",
        f"{SCALE}/config.json", f"{SCALE}/tasks/*/result.json", f"{SCALE}/summary/stage_*.csv",
        f"{SCALE}/summary/gated/*.csv",
    ],
    "dataset": [*DESCRIPTION, f"{PAPER_CACHE}/phys_train.npy", f"{PAPER_CACHE}/phys_val.npy",
                f"{PAPER_CACHE}/phys_test.npy"],
    "readouts": [f"{PAPER}/tasks/*/task.json", f"{PAPER}/tasks/*/readouts.npz",
                 f"{SCALE}/tasks/*/task.json", f"{SCALE}/tasks/*/readouts.npz"],
}
STALE = [                                            # not in the record: the present code does not write these files
    f"{SCALE}/summary/gated/variance_A.csv",         # test S is not a complete grid (pipeline/gated.py)
]
FULL_REQUIRED = [                                    # the complete data root must hold the items and at least these
    f"{PAPER}/tasks/*/test.pkl", f"{PAPER}/derived/lt/*.npz",
    "cache/pipeline_data_a5c928fc360c/meta.json",    # fine-time-step data
]
POSTPROCESSING = [                                   # files of the repository copied into postprocessing/ of `results`
    "analysis/make_figures.py", "analysis/common.py", "analysis/horizon_cap.py",
    "pipeline/__init__.py", "pipeline/config.py", "pipeline/gated.py", "pipeline/references.py",
    "pipeline/lyapunov.py", "pipeline/metrics.py", "pipeline/configs/paper.yaml",
    "figures/NUMBERS.md", "figures/NUMBERS_additional.md",
]
RECORD_FILES = {                                     # files of data_record/ and their place in the items
    "README.md": ("README.md", ("results", "dataset", "readouts")),
    "draw_figures.py": ("postprocessing/draw_figures.py", ("results",)),
    "requirements.txt": ("postprocessing/requirements.txt", ("results",)),
}
ENVIRONMENT_KEYS = ("host", "git_commit", "git_dirty")
DATE_KEYS = {"finished": ("experiments/*/tasks/*/result.json",),
             "created": ("experiments/*/config.json", "cache/*/meta.json")}
OBSOLETE_KEYS = {"physical_fixed_mean": ("analysis/latent_les/*.json",)}
NULL_FOR_INFINITY = ("analysis/shot_noise.json", "analysis/shot_noise_vpt_capped.json")


def left_out(rel):
    """Reason why the file at `rel` (POSIX path relative to the data root) is not archived, or None if it is."""
    *folders, name = rel.split("/")
    if any(part.startswith(".") for part in [*folders, name]) or "__MACOSX" in folders \
            or name in ("Thumbs.db", "desktop.ini") or name.endswith("~"):
        return "hidden or operating-system file"
    if "logs" in folders or name.endswith((".log", ".out", ".err")) or name in ("stdout", "stderr"):
        return "log or console output"
    if name == "LOCK" or ".tmp" in name:
        return "lock or temporary file"
    if folders[:1] == ["experiments"] and name.startswith("estimate_") and name.endswith(".json"):
        return "timing cache of one machine"
    if rel == "analysis/shot_noise_onestep.json":
        return "output of a script that is not part of this code"
    if not folders and name.startswith("MANIFEST.") and name.endswith(".json"):
        return "manifest of an extracted archive"
    return None


def select(root, mode):
    """Sorted relative paths of the files to archive, and the number of files left out for each reason."""
    required = [p for patterns in ITEMS.values() for p in patterns] + FULL_REQUIRED if mode == "full" else ITEMS[mode]
    matches = {pattern: sorted(root.glob(pattern)) for pattern in required}
    missing = [pattern for pattern, found in matches.items() if not found]
    if missing:
        sys.exit(f"{root} is not a complete data root for `{mode}`; nothing matches:\n  " + "\n  ".join(missing))
    if mode == "full":
        found = [Path(folder, name) for folder, dirs, files in os.walk(root)
                 for name in files + [d for d in dirs if os.path.islink(os.path.join(folder, d))]]
    else:
        found = [path for pattern in ITEMS[mode] for path in matches[pattern]]
    keep, reasons = set(), collections.Counter()
    for path in found:
        rel = path.relative_to(root).as_posix()
        reason = left_out(rel)
        if reason is None and mode != "full" and rel in STALE:
            reason = "table that the present code does not write"
        if reason:
            reasons[reason] += 1
        elif path.is_symlink() or not path.is_file():
            sys.exit(f"not a regular file: {rel} (the archives hold regular files only)")
        else:
            keep.add(rel)
    return sorted(keep), reasons


def _matches(rel, patterns):
    return any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns)


def _finite(obj):
    """`obj` with None in place of every number that is not finite."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {key: _finite(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_finite(value) for value in obj]
    return obj


def archived_bytes(root, rel):
    """Content to archive for the JSON record at `rel`, or None if the file is archived as it is. The changes are those
    listed in the module docstring and no other: the record is written as the scripts write it (json.dumps with
    indent=1, keys in the stored order), and a record that this does not reproduce byte for byte before the changes
    is refused."""
    path = root / rel
    if path.suffix != ".json":
        return None
    raw = path.read_bytes()
    try:
        record = json.loads(raw)
    except ValueError:
        return None
    changed = False
    if isinstance(record, dict):
        environment = record.get("environment")
        if isinstance(environment, dict):
            for key in ENVIRONMENT_KEYS:
                if key in environment:
                    del environment[key]
                    changed = True
        for key, patterns in {**DATE_KEYS, **OBSOLETE_KEYS}.items():
            if key in record and _matches(rel, patterns):
                del record[key]
                changed = True
    strict = rel in NULL_FOR_INFINITY                  # these two files are archived as valid JSON
    if strict and _finite(record) != record:
        record, changed = _finite(record), True
    if not changed:
        return None
    if json.dumps(json.loads(raw), indent=1).encode() != raw:
        sys.exit(f"{path}: not in the layout written by the scripts; it cannot be rewritten without other changes")
    return json.dumps(record, indent=1, allow_nan=not strict).encode()


def sha256(source):
    """SHA-256 of a file (path) or of an open binary stream."""
    digest = hashlib.sha256()
    stream = open(source, "rb") if isinstance(source, (str, Path)) else source
    with stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def record_members(mode):
    """Members of an item that come from the repository: {path in the item: content}."""
    members = {}
    for name, (place, items) in RECORD_FILES.items():
        if mode in items:
            members[place] = (REPO / "data_record" / name).read_bytes()
    members["LICENSE"] = (REPO / "LICENSE").read_bytes()
    if mode == "results":
        for rel in POSTPROCESSING:
            members[f"postprocessing/{rel}"] = (REPO / rel).read_bytes()
    return members


def pack(root, mode, out):
    if out.resolve() == root or root in out.resolve().parents:
        sys.exit(f"the output folder {out} is inside the data root; choose another one with --out")
    files, reasons = select(root, mode)
    out.mkdir(parents=True, exist_ok=True)
    rewritten, listed = {}, {}
    for rel in files:
        data = archived_bytes(root, rel)
        if data is None:
            listed[rel] = {"bytes": (root / rel).stat().st_size, "sha256": sha256(root / rel)}
        else:
            rewritten[rel] = data
            listed[rel] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {"format": 1, "archive": mode, "n_files": len(listed),
                "total_bytes": sum(entry["bytes"] for entry in listed.values()), "files": listed}
    n_rewritten = len(rewritten)
    rewritten[f"MANIFEST.{mode}.json"] = (json.dumps(manifest, indent=1) + "\n").encode()
    names = sorted(rewritten.keys() | listed.keys())
    if mode == "full":
        archive = out / "cae_rfqrc_data_full.tar"
    else:
        archive = out / {"results": "cae_rfqrc_results.zip", "dataset": "cae_rfqrc_ks_dataset.zip",
                         "readouts": "cae_rfqrc_readouts.zip"}[mode]
    try:
        if mode == "full":
            with tarfile.open(archive, "w", format=tarfile.GNU_FORMAT) as tar:
                for rel in names:
                    member = tarfile.TarInfo(f"{TOP}/{rel}")       # regular file, no owner, no group, time 0
                    member.mode, member.mtime, member.uid, member.gid, member.uname, member.gname = \
                        0o644, 0, 0, 0, "", ""
                    if rel in rewritten:
                        member.size = len(rewritten[rel])
                        tar.addfile(member, io.BytesIO(rewritten[rel]))
                    else:
                        member.size = listed[rel]["bytes"]
                        with open(root / rel, "rb") as stream:
                            tar.addfile(member, stream)
            with tarfile.open(archive) as tar:                     # read the archive back: it must match the manifest
                stored = {member.name[len(TOP) + 1:]: sha256(tar.extractfile(member)) for member in tar}
        else:
            extra = record_members(mode)
            with zipfile.ZipFile(archive, "w", allowZip64=True) as zf:
                def add(name, data=None, source=None):             # regular file, fixed date, no extra field
                    info = zipfile.ZipInfo(f"{RECORD}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
                    info.compress_type, info.create_system, info.external_attr = zipfile.ZIP_DEFLATED, 3, 0o100644 << 16
                    if data is not None:
                        zf.writestr(info, data, compresslevel=6)
                    else:
                        with open(source, "rb") as stream, zf.open(info, "w", force_zip64=False) as member:
                            for block in iter(lambda: stream.read(1 << 22), b""):
                                member.write(block)
                for name in sorted(extra):
                    add(name, data=extra[name])
                for rel in names:
                    if rel in rewritten:
                        add(f"{TOP}/{rel}", data=rewritten[rel])
                    else:
                        add(f"{TOP}/{rel}", source=root / rel)
            with zipfile.ZipFile(archive) as zf:                   # read the archive back: it must match the manifest
                prefix = f"{RECORD}/{TOP}/"
                stored = {name[len(prefix):]: sha256(zf.open(name)) for name in zf.namelist()
                          if name.startswith(prefix)}
        del stored[f"MANIFEST.{mode}.json"]
        if stored != {rel: entry["sha256"] for rel, entry in listed.items()}:
            sys.exit("the data root changed while it was packed; run again")
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    print(f"{archive}")
    print(f"  data files: {len(listed)} ({manifest['total_bytes']} bytes) and the manifest")
    if mode != "full":
        print(f"  files of the repository: {len(extra)}")
    print(f"  JSON records archived with the changes of the module docstring: {n_rewritten}")
    for reason, n in sorted(reasons.items()):
        print(f"  left out, {reason}: {n}")
    print(f"  archive: {archive.stat().st_size} bytes, SHA-256 {sha256(archive)}")


def verify(root):
    manifests = sorted(root.glob("MANIFEST.*.json"))
    if not manifests:
        sys.exit(f"no manifest (MANIFEST.<item>.json) in {root}")
    digests, failed = {}, False
    for path in manifests:
        manifest = json.loads(path.read_text())
        files = manifest.get("files", {})
        problems = []
        if manifest.get("format") != 1 or manifest.get("n_files") != len(files) \
                or manifest.get("total_bytes") != sum(entry["bytes"] for entry in files.values()):
            problems.append("the manifest is not consistent with its own list of files")
        for rel, entry in files.items():
            file = root / rel
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                problems.append(f"path outside the data root: {rel}")
            elif not file.is_file():
                problems.append(f"missing: {rel}")
            elif file.stat().st_size != entry["bytes"]:
                problems.append(f"size differs: {rel}")
            else:
                if rel not in digests:
                    digests[rel] = sha256(file)
                if digests[rel] != entry["sha256"]:
                    problems.append(f"SHA-256 differs: {rel}")
        print(f"{path.name}: {len(files)} files, {manifest.get('total_bytes')} bytes: "
              + ("OK" if not problems else f"{len(problems)} PROBLEMS"))
        for problem in problems[:20]:
            print(f"  {problem}")
        if len(problems) > 20:
            print(f"  ... and {len(problems) - 20} more")
        failed = failed or bool(problems)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=(*ITEMS, "full", "verify"))
    parser.add_argument("--data-root", default=os.environ.get("CAE_QESN_DATA", REPO / "data"),
                        help="data root (default: $CAE_QESN_DATA or <repository>/data)")
    parser.add_argument("--out", default=".", help="folder of the archive (default: current directory)")
    args = parser.parse_args()
    root = Path(args.data_root).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"data root not found: {root}")
    if args.mode == "verify":
        return verify(root)
    return pack(root, args.mode, Path(args.out).expanduser())


if __name__ == "__main__":
    sys.exit(main())
