#!/usr/bin/env python3
"""Self-test for verify_rco_allocation.py, no real model needed.

Builds a synthetic two-shard "release" from the manifest fixture in testdata/
(all 911 weight tensors at two blocks each, plus the SSD n-gram table shard),
then checks the verifier:
  1. accepts a faithful build (both shards, with the PLE-only shard 2)
  2. accepts the weights shard alone
  3. rejects a build with one tensor's type swapped
  4. rejects a build with a stray tensor not in the manifest

  python3 test_verify_rco_allocation.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "gguf-py"))

import numpy as np  # noqa: E402
import gguf        # noqa: E402

VERIFY = HERE / "verify_rco_allocation.py"
MANIFEST = HERE / "testdata" / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S.rco-allocation.txt"
PLE_NAME = "per_layer_token_embd.weight"


def parse_entries(path):
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        name, _, tname = line.partition(":")
        out.append((name.strip(), tname.strip().upper()))
    return out


def make_tensor_bytes(qtype, n_blocks=2):
    """uint8 raw block bytes for n_blocks of qtype (1-D)"""
    blck_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    return np.zeros((n_blocks * type_size,), dtype=np.uint8)


def build_gguf(path, entries, extra=None, mutate=None):
    """write a tiny GGUF with every (name, type) at 2 blocks; mutate = {(name): type}"""
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_uint32("general.file_type", 0)
    written = set()
    for name, tname in entries:
        use = mutate.get(name, tname) if mutate else tname
        qtype = gguf.GGMLQuantizationType[use]
        w.add_tensor(name, make_tensor_bytes(qtype), raw_dtype=qtype)
        written.add(name)
    for name, tname in (extra or []):
        if name in written:
            continue
        qtype = gguf.GGMLQuantizationType[tname]
        w.add_tensor(name, make_tensor_bytes(qtype), raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run_verify(shards, manifest):
    r = subprocess.run([sys.executable, str(VERIFY), *[str(s) for s in shards], str(manifest)],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main():
    if not MANIFEST.exists():
        print(f"FAIL: missing fixture {MANIFEST}")
        return 1
    entries = [e for e in parse_entries(MANIFEST) if e[0] != PLE_NAME]
    print(f"fixture: {len(entries)} manifest tensors")

    fails = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        # 1. faithful two-shard build (weights + PLE-only n-gram shard)
        s1 = td / "rel-00001-of-00002.gguf"
        s2 = td / "rel-00002-of-00002.gguf"
        build_gguf(str(s1), entries)
        build_gguf(str(s2), [], extra=[(PLE_NAME, "BF16")])
        rc, out = run_verify([s1, s2], MANIFEST)
        ok = rc == 0 and "OK:" in out
        print(f"[{'PASS' if ok else 'FAIL'}] faithful two-shard build accepted")
        if not ok:
            fails += 1
            print(out)

        # 2. weights shard alone
        rc, out = run_verify([s1], MANIFEST)
        ok = rc == 0 and "OK:" in out
        print(f"[{'PASS' if ok else 'FAIL'}] weights shard alone accepted")
        if not ok:
            fails += 1
            print(out)

        # 3. one tensor's type swapped -> must be caught
        bad = td / "bad-type.gguf"
        victim = next(n for n, t in entries if t == "Q8_0")
        build_gguf(str(bad), entries, mutate={victim: "Q6_K"})
        rc, out = run_verify([bad], MANIFEST)
        ok = rc == 1 and "type mismatch" in out and victim in out
        print(f"[{'PASS' if ok else 'FAIL'}] swapped type ({victim}) rejected with a type mismatch")
        if not ok:
            fails += 1
            print(out)

        # 4. a stray tensor not in the manifest -> must be caught
        stray = td / "stray.gguf"
        build_gguf(str(stray), entries, extra=[("blk.999.mystery.weight", "Q8_0")])
        rc, out = run_verify([stray], MANIFEST)
        ok = rc == 1 and "not in manifest" in out
        print(f"[{'PASS' if ok else 'FAIL'}] stray tensor rejected")
        if not ok:
            fails += 1
            print(out)

    if fails == 0:
        print("\nALL test_verify_rco_allocation CHECKS PASSED")
    else:
        print(f"\n{fails} test_verify_rco_allocation CHECK(S) FAILED")
    return fails


if __name__ == "__main__":
    sys.exit(main())
