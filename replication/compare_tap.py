import re
import sys
from pathlib import Path

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
SKIP = ("INFO ", "files in ")
TOLERANCE = 0.01


def body(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    end = next(i for i, line in enumerate(lines) if "files in " in line)
    return [line for line in lines[:end] if line.strip() and not line.lstrip().startswith(SKIP)]


def compare(reference: Path, actual: Path) -> bool:
    ref_lines, act_lines = body(reference), body(actual)
    if len(ref_lines) != len(act_lines):
        print(f"line count differs: {len(ref_lines)} vs {len(act_lines)}")
        return False
    ok = True
    worst = 0.0
    numbers = 0
    for ref, act in zip(ref_lines, act_lines):
        if NUMBER.sub("#", ref) != NUMBER.sub("#", act):
            print(f"text differs:\n  ref: {ref.strip()}\n  act: {act.strip()}")
            ok = False
            continue
        for r, a in zip(map(float, NUMBER.findall(ref)), map(float, NUMBER.findall(act))):
            numbers += 1
            diff = abs(a - r) / abs(r) if r else abs(a)
            worst = max(worst, diff)
            if diff > TOLERANCE:
                print(f"off by {diff:.2%}:\n  ref: {ref.strip()}\n  act: {act.strip()}")
                ok = False
    print(f"{actual.name}: {len(ref_lines)} lines, {numbers} numbers, worst diff {worst:.3%}, {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    results = [compare(Path(ref), Path(act)) for ref, act in zip(sys.argv[1::2], sys.argv[2::2])]
    sys.exit(0 if all(results) else 1)
