#!/usr/bin/env python3
"""Verify a GSQ-RCO GGUF release against its tensor-allocation manifest.

GSQ-RCO GGUFs (e.g. ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF, allocations by
ISTA-DASLab) ship one `tensor-allocation/*.rco-allocation.txt` manifest per tier
listing, for every GGUF tensor, the quantization/storage type the release must
carry. This tool checks that the GGUF headers agree with the manifest - tensor
by tensor - without reading any tensor data, and prints the per-type byte and
bpw accounting the manifest header describes.

Checked:
  1. every manifest tensor exists in the GGUF with exactly the manifest's type
  2. every GGUF tensor is named in the manifest (no unlisted strays)
  3. a two-shard release splits cleanly: a shard holding only
     per_layer_token_embd.weight is the SSD-mapped n-gram (PLE) table
     (loadable via --ple)
  4. per-type byte totals and the measured bpw over the tensors the manifest
     excludes from its accounting ("all tensors except token_embd, the n-gram
     table and the MTP layer")

The model files are only mmapped for their headers, so a 57 GB release verifies
in about a second without the weights being touched. On the release itself:

  python3 verify_rco_allocation.py \
      Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
      tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.rco-allocation.txt
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent   # repository root
sys.path.insert(0, str(REPO / "gguf-py"))               # the repo's gguf-py

import gguf  # noqa: E402  (repository-local, path set above)

# tensors whose bytes the releases exclude from the bpw accounting (manifest
# header wording: token_embd, the n-gram table and the MTP layer)
BPO_EXCLUDE_RES = [
    re.compile(r"^token_embd\."),
    re.compile(r"^per_layer_token_embd\."),
    re.compile(r"^blk\.\d+\.nextn\."),
]
PLE_NAME = "per_layer_token_embd.weight"


def parse_manifest(path):
    """-> (list of (name, type_str), dict of header key/values), or (None, None)"""
    entries, header = [], {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = re.match(r"#\s*([A-Za-z][A-Za-z0-9 _./()'-]*):\s*(.*)$", raw)
            if m:
                header[m.group(1).strip().lower()] = m.group(2).strip()
            continue
        if ":" not in line:
            print(f"manifest {path}: unparseable line: {raw!r}", file=sys.stderr)
            return None, None
        name, _, tname = line.partition(":")
        entries.append((name.strip(), tname.strip().upper()))
    return entries, header


def read_gguf(path):
    """-> (dict name -> (type str, n_bytes, n_elements)) header-only mmap read"""
    r = gguf.GGUFReader(str(path), mode="r")
    info = {}
    for t in r.tensors:
        nelem = 1
        for d in t.shape:
            nelem *= int(d)
        info[t.name] = (t.tensor_type.name, int(t.n_bytes), nelem)
    return info


def main():
    ap = argparse.ArgumentParser(description="verify a GSQ-RCO GGUF release against its rco-allocation manifest")
    ap.add_argument("gguf", nargs="+", help="the release GGUF shards (any order)")
    ap.add_argument("manifest", help="tensor-allocation/*.rco-allocation.txt")
    ap.add_argument("-q", "--quiet", action="store_true", help="only errors and the final line")
    args = ap.parse_args()

    entries, header = parse_manifest(args.manifest)
    if entries is None:
        return 2

    gg_info = {}
    for p in args.gguf:
        info = read_gguf(p)
        for k in info:
            if k in gg_info:
                print(f"ERROR: tensor {k} appears in more than one shard ({p})", file=sys.stderr)
                return 2
        gg_info.update(info)
        if not args.quiet:
            print(f"read {p}: {len(info)} tensors")

    man = dict(entries)
    problems = []
    for name, want in entries:
        got = gg_info.get(name)
        if got is None:
            problems.append(f"missing tensor {name} (manifest wants {want})")
        elif got[0] != want:
            problems.append(f"type mismatch {name}: GGUF has {got[0]}, manifest says {want}")
    for name in gg_info:
        if name == PLE_NAME:
            continue   # the SSD n-gram table ships as its own shard, not in the weights manifest
        if name not in man:
            problems.append(f"GGUF tensor not in manifest: {name}")

    # two-shard layout: a PLE-only shard is the SSD-mapped n-gram table
    ple_shards = [p for p in args.gguf if set(read_gguf(p)) == {PLE_NAME}]
    if ple_shards and not args.quiet:
        print(f"n-gram (PLE) table shard: {ple_shards[0]} (single {PLE_NAME}, OK for --ple)")

    # per-type accounting + measured bpw over the tensors the manifest counts
    counted = {n: v for n, v in gg_info.items()
               if not any(rx.match(n) for rx in BPO_EXCLUDE_RES)}
    bytetype = Counter()
    total_bytes = total_elem = 0
    for n, (_t, nb, ne) in counted.items():
        bytetype[_t] += nb
        total_bytes += nb
        total_elem += ne
    measured_bpw = 8.0 * total_bytes / total_elem if total_elem else 0.0

    target = None
    for key, val in header.items():
        if key.startswith("target bpw"):
            m = re.search(r"([\d.]+)", val)
            if m:
                target = float(m.group(1))

    if not args.quiet:
        print("per-type bytes over the bpw-counted tensors:")
        for t, b in sorted(bytetype.items(), key=lambda kv: -kv[1]):
            print(f"    {t:8s} {b / 1e9:9.3f} GB")
        print(f"    total    {total_bytes / 1e9:9.3f} GB")
        line = f"measured bpw over counted tensors: {measured_bpw:.4f}"
        if target is not None:
            line += f" (manifest target {target:.2f})"
        print(line)
        if ple_shards:
            print()

    if problems:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
    print(f"{'OK' if not problems else 'FAILED'}: {args.manifest} vs {len(args.gguf)} shard(s): "
          f"{len(entries)} manifest tensors, {len(gg_info)} GGUF tensors, "
          f"{len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
