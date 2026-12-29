#!/usr/bin/env python3
"""Verify this release offline with the Python standard library."""
import sys

sys.dont_write_bytecode = True
if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or later required")

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parent
MANIFEST = "SHA256SUMS"
BANNER_PATH = "assets/overview.png"
BANNER_SHA256 = "dcc4d905fb61e9eeff00ee437463ac136f3ee0199b329c087c067437b9caf27b"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory(root):
    files = {}
    seen = set()

    def visit(folder):
        for path in folder.iterdir():
            name = path.relative_to(root).as_posix()
            info = path.lstat()
            require(not stat.S_ISLNK(info.st_mode), "symlink in checkout")
            if name == ".git":
                require(stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode), "Git metadata")
                continue
            require(re.fullmatch(r"[a-zA-Z0-9_.+-]+", path.name)
                    and path.name.casefold() not in {".git", ".ds_store", "__pycache__"}
                    and not path.name.endswith("."), "unsafe path")
            require(name.casefold() not in seen, "case collision")
            seen.add(name.casefold())
            if stat.S_ISDIR(info.st_mode):
                require(any(path.iterdir()), "empty directory")
                visit(path)
            else:
                require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "non-regular or linked file")
                files[name] = path

    visit(root)
    return files


def checksums(files):
    return "".join(f"{digest(files[name].read_bytes())}  {name}\n"
                   for name in sorted(files) if name != MANIFEST).encode("ascii")


# Generic hygiene rules only (paths, credentials, network addresses, telemetry).
FORBIDDEN = {
    "local path": r"/(?:users|home|mnt|root|tmp|workspace|volumes)/|(?<![a-z0-9_])/scra[t]ch/|/private/t[m]p"
                  r"|[a-z]:[/\\]+users[/\\]|file[:]//|[~]/\.(?:ssh|config)/|/va[r]/folders/",
    "network or contact": r"\.(?:internal|local|corp)\b|\b(?:\d{1,3}[.]){3}\d{1,3}\b"
                          r"|\b[a-z0-9._+-]+@[a-z0-9.-]+[.][a-z]{2,}\b",
    "device telemetry": r"(?:power|energy)[_-](?:avg|max|mean|total|used|samples|per|gpu|estimate|mw)"
                        r"|gpu[\W_]*(?:avg[_-]?|total[_-]?)?(?:power|energy|wat[t]s?)"
                        r"|(?:power|energy)[\W_]*(?:gpu|draw|usage|consumption|limit|wat[t]s?|k[w]h|wh|jou[l]es?|mj|[wj]\b)"
                        r"|(?:wat[t]s?|jou[l]es?|k[w]h)\b|[\"']power[\"']\s*:",
    "credential": r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-[\w-]{8,}|gh[pousr]_\w{8,}"
                  r"|glpat-[\w-]+|github_pat_\w+|hf_[a-z0-9]{8,}|xox[baprs]-[\w-]+|(?:AKIA|ASIA)[A-Z0-9]{16}"
                  r"|AIza[\w-]{25,}|eyJ[\w-]+[.]eyJ[\w-]+[.][\w-]+)"
                  r"|(?:api[_-]?key|access[_-]?key|secret|password|passwd|token)[\"']?\s*[:=]\s*\S"
                  r"|\bbearer\s+[\w.-]+|https?://[^/\s]+@",
}
PATTERNS = [(label, re.compile(rule, re.I)) for label, rule in FORBIDDEN.items()]


def hygiene(text):
    text = unicodedata.normalize("NFKC", text)
    require(not re.search(r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", text),
            "control character")
    for label, rule in PATTERNS:
        match = rule.search(text)
        if match:
            line = text.count("\n", 0, match.start()) + 1
            raise ValueError(f"privacy violation ({label}) on line {line}")


def check_banner(data):
    require(data.startswith(PNG_MAGIC), "invalid PNG header")
    pos = len(PNG_MAGIC)
    chunks = []
    while pos < len(data):
        require(pos + 12 <= len(data), "truncated PNG chunk")
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        end = pos + 12 + length
        require(end <= len(data), "PNG chunk exceeds file")
        require(ctype in (b"IHDR", b"IDAT", b"IEND"), f"disallowed PNG chunk {ctype!r}")
        chunks.append(ctype)
        pos = end
    require(chunks and chunks[0] == b"IHDR" and chunks[-1] == b"IEND", "malformed PNG structure")
    require(digest(data) == BANNER_SHA256, "banner digest mismatch")


def strict_json(text):
    def number(s):
        x = float(s)
        require(math.isfinite(x), "nonfinite number")
        return x

    def mapping(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs) and "" not in obj, "duplicate or empty key")
        return obj

    return json.loads(text, parse_constant=number, parse_float=number, object_pairs_hook=mapping)


def inspect_files(files, root):
    resolved_root = root.resolve()
    for name, path in files.items():
        hygiene(name)
        try:
            if name == BANNER_PATH:
                check_banner(path.read_bytes())
                continue
            text = path.read_bytes().decode("utf-8")
            hygiene(text)
            if name.endswith(".py"):
                tree = ast.parse(text, filename=name)
                compile(tree, name, "exec")
            elif name.endswith(".json"):
                hygiene(json.dumps(strict_json(text), ensure_ascii=False))
            elif name.endswith(".md"):
                md_links = re.findall(r"\]\(([^)]+)\)", text)
                html_links = re.findall(r'(?:src|href)="([^"]+)"', text)
                for link in md_links + html_links:
                    if not link.startswith("https://"):
                        target = (path.parent / link.partition("#")[0]).resolve()
                        require(target.is_relative_to(resolved_root) and target.exists(), "broken local link")
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error


def verify_inventory(root, *, subset=False):
    files = inventory(root)
    inspect_files(files, root)
    require(MANIFEST in files and files[MANIFEST].read_bytes() == checksums(files),
            "checksum or inventory mismatch")
    if not subset:
        names = "\n".join(sorted(files)).encode("ascii")
        require(digest(names) == "801b821856cab8539b60cf12f000d868bd3ac184019dd1a36060b44db710c7b1", "unexpected release paths")
        # Pin the recorded inputs as well as the calculations derived from them.
        records = [hashlib.sha256(files[n].read_bytes()).digest()
                   for n in sorted(files) if n.endswith((".csv", ".json"))]
        require(digest(b"".join(records)) == "f6aefe78e9a53cba98e93ab3898d222911e75ff73312104a1dbfe1b329ec6087", "measurement data changed")
    return files


def run(script, *args, cwd):
    env = dict(os.environ, TMPDIR=str(cwd), TEMP=str(cwd), TMP=str(cwd))
    return subprocess.run([sys.executable, "-I", "-B", "-S", str(script), *map(str, args)],
                          cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", timeout=180)


def check_program(script, *args, cwd):
    result = run(ROOT / script, *args, cwd=cwd)
    require(result.returncode == 0, f"{script} failed: {result.stderr or result.stdout}")
    return result.stdout.strip()


def canonical(value):
    # Summation and math libraries can differ in their last digits.
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if isinstance(value, float):
        require(math.isfinite(value), "nonfinite output")
        return format(value, ".10g")
    return value


def table_digest(path):
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream, strict=True))
        require(all(len(row) == len(rows[0]) for row in rows), "ragged table")
        for row in rows[1:]:
            for i, cell in enumerate(row):
                if re.fullmatch(r"-?\d+\.\d+(?:e[+-]?\d+)?|-?\d+e[+-]?\d+", cell):
                    row[i] = float(cell)
        values, count = rows, len(rows) - 1
    else:
        values = strict_json(path.read_text(encoding="utf-8"))
        count = len(values)
    data = json.dumps(canonical(values), sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return count, digest(data.encode("ascii"))


# Include headers, order, verdicts, controls and all derived quantities.
# Counts refer to CSV data rows or top-level JSON keys.
TABLES = {
    "attention_calibration_summary.json": (3, 'f986ad0bbe7893cdeb17453a1cc9c8d3c74630589225c05fd22d71e6812428c0'),
    "attention_costs.csv": (7, 'bbc6606ba6f782ae9616092e1f241774ab489530233df6ec857a763baf59eea7'),
    "attention_tables.csv": (73, '80e91ab97242fabe9a3502f92359df4757d3c05de5abc3961a06d7ed5b856fb8'),
    "compute_summary.json": (7, '3c1d8d94574105e7f583637d4a33068b48325758103500ea1f1232b2817e1686'),
    "continuation_contrasts.csv": (10, 'f9d80ffbdf5b46cef167ab4a99908b82aa73315a0c0a6816575674479195945d'),
    "continuation_gain_drift.csv": (6, '293b06c6cf300441e8b76b6d3a9ca6891a99ce4d28cd8b1a601e99e4317243b7'),
    "continuation_projections.csv": (26, 'd2fee1805504458a089d343eefa54bd48a2df86d47c291fbcbf3123b061e3a1d'),
    "normalization_summary.json": (4, '784246fe7db16bdffdfe4c1ee2ab4cc094e69acda263415461f4769aaee625b7'),
    "store_contrasts.csv": (26, '6e8a3ba7dd100270c9900f81737d1ec87f16d8432295473423442f5679a65e32'),
    "te_gradient_probe_counts.csv": (3, '528526ad5ca9916bb89bbadfb6ff2a6c923139c41c7ae26649b8e633b1c0d359'),
    "weight_use_summary.csv": (2, '5b2b2ab76616480a94028d89e998f3741634d4e24549800974694a9552d52da6'),
}


def suite(work):
    exact = check_program("operators/run_exact.py", cwd=work)
    require(exact.endswith("All exact checks passed.") and exact.count("(final result matches)") == 4,
            "incomplete exact checks")
    print(exact.splitlines()[-1])
    output = work / "tables"
    report = check_program("results/analyze.py", "--output-dir", output, cwd=work)
    require({p.name for p in output.iterdir()} == TABLES.keys(), "analysis output inventory")
    for name, expected in TABLES.items():
        require(table_digest(output / name) == expected, f"numeric mismatch in {name}")
    print(report)
    print(f"PASS all fields of {len(TABLES)} generated tables and summaries")
    for name in ("store_site_statistics", "store_paired"):
        out = check_program(f"training/probes/{name}.py", "--selftest", cwd=work)
        require(out.endswith("CHECK PASS (standard library)"), name)
    for script, marker in (("run", "--execute"), ("prep_fineweb_edu", "tokenize")):
        out = check_program(f"training/{script}.py", "--help", cwd=work)
        require("usage:" in out.lower() and marker in out, script)
    print("PASS probe algebra and both training command-line interfaces")


def rejected(root, reason):
    try:
        verify_inventory(root, subset=True)
    except ValueError as error:
        if reason in str(error):
            return
        raise
    raise ValueError(f"missed {reason}")


def controls(work):
    root = work / "control"
    root.mkdir()
    script = root / "analyze.py"
    data = root / "compute_summary.json"
    for path in (script, data):
        shutil.copyfile(ROOT / "results" / path.name, path)
    manifest = root / MANIFEST
    manifest.write_bytes(checksums(inventory(root)))
    verify_inventory(root, subset=True)

    original = data.read_bytes()
    data.write_bytes(original + b"\n")
    rejected(root, "checksum or inventory mismatch")
    print("PASS checksum control")

    changed = strict_json(original.decode("utf-8"))
    changed["total_gpu_hours"] += 1
    data.write_text(json.dumps(changed), encoding="utf-8")
    manifest.write_bytes(checksums(inventory(root)))
    verify_inventory(root, subset=True)
    result = run(script, "--output-dir", work / "invalid", cwd=work)
    require(result.returncode != 0 and "ValueError: Unexpected GPU-hour total" in result.stderr,
            "numeric control did not reject altered hours")
    print("PASS numeric control with matching checksums")

    data.write_bytes(original)
    with script.open("a", encoding="utf-8") as stream:
        stream.write("\n# /" + "home" + "/example/data\n")
    manifest.write_bytes(checksums(inventory(root)))
    rejected(root, "privacy violation (local path)")
    print("PASS hygiene control with matching checksums")

    banner_root = work / "banner_control"
    (banner_root / "assets").mkdir(parents=True)
    (banner_root / BANNER_PATH).write_bytes(PNG_MAGIC + b"\x00" * 16)
    (banner_root / MANIFEST).write_bytes(checksums(inventory(banner_root)))
    rejected(banner_root, "assets/overview.png:")
    print("PASS banner integrity control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true", help="also test deliberate failure controls")
    args = parser.parse_args()
    files = verify_inventory(ROOT)
    print(f"PASS {len(files)} files, {len(files)-1} checksums, banner integrity and hygiene")
    print(f"PASS {sum(n.endswith('.py') for n in files)} Python sources compiled in memory")
    # Avoid even tempfile's write probe in the checkout if TMPDIR points here.
    candidates = [os.environ.get(key) for key in ("TMPDIR", "TEMP", "TMP")]
    candidates.extend(["/tmp", "/var/tmp", os.environ.get("SystemRoot")])
    parent = next((Path(s).resolve() for s in candidates if s and Path(s).is_dir()
                   and not Path(s).resolve().is_relative_to(ROOT) and os.access(s, os.W_OK)), None)
    require(parent is not None, "set TMPDIR to a writable directory outside the checkout")
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        work = Path(directory)
        suite(work)
        if args.control:
            controls(work)
    verify_inventory(ROOT)
    print("PASS offline verification. No GPU experiments were run.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"FAIL {error}")
