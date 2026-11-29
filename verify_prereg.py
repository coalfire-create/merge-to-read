"""Check the SHA-256 of experiment scripts against validation/PREREG_HASHES.txt.
Usage: python verify_prereg.py        (run from the repo root)
Lines are '<sha256>  <file>' (or '<file>  <sha256>  (note)'); '---' lines are comments. A file can have several
recorded hashes (superseded versions); it passes if the current hash equals ANY recorded one, and the one that matches is shown.
data/genqa.json is not shipped (dataset licences); it is rebuilt by validation/genqa_data.py and reported as SKIPPED if absent."""
import hashlib, re, sys
from pathlib import Path
V = Path(__file__).resolve().parent / "validation"
rec = {}
for ln in open(V / "PREREG_HASHES.txt"):
    if ln.startswith("---") or not ln.strip(): continue
    m = re.search(r"\b([0-9a-f]{64})\b", ln); f = [t for t in ln.split() if t.endswith((".py", ".json"))]
    if m and f: rec.setdefault(f[0], []).append(m.group(1))
bad = 0
for f, hs in rec.items():
    p = V / f
    if not p.exists(): print(f"SKIPPED  {f} (not shipped)"); continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h in hs: print(f"OK       {f}  {h[:8]} (recorded #{hs.index(h)+1} of {len(hs)})")
    else: print(f"MISMATCH {f}  {h[:8]} not in {[x[:8] for x in hs]}"); bad += 1
sys.exit(1 if bad else 0)
