"""Regenerate every PyTorch reference fixture and compare it with the committed file.

Numbers are compared with the tolerance the Rust tests use (|a - b| <= 1e-5 * max(1, |b|)),
not byte for byte: PyTorch's CPU kernels can round the last digit differently on another
machine. Keys, value counts and non-numeric tokens must match exactly.

Run from the repo root: python .github/scripts/check_fixtures.py
"""
import pathlib
import subprocess
import sys

TOL = 1e-5


def parse(text):
    return {
        parts[0]: parts[1:]
        for parts in (line.split() for line in text.splitlines())
        if parts
    }


def differences(want, got):
    for key in sorted(want.keys() | got.keys()):
        if key not in got or key not in want:
            yield f"{key}: only in {'committed' if key in want else 'regenerated'} file"
            continue
        a, b = want[key], got[key]
        if len(a) != len(b):
            yield f"{key}: {len(a)} values committed, {len(b)} regenerated"
            continue
        for i, (x, y) in enumerate(zip(a, b)):
            try:
                fx, fy = float(x), float(y)
            except ValueError:
                if x != y:
                    yield f"{key}[{i}]: {x!r} vs {y!r}"
                continue
            if abs(fx - fy) > TOL * max(1.0, abs(fx)):
                yield f"{key}[{i}]: committed {x}, regenerated {y}"


def main():
    generators = sorted(pathlib.Path(".").glob("*/tests/fixtures/gen_*_reference.py"))
    if not generators:
        sys.exit("no fixture generators found; run from the repo root")
    failed = False
    for gen in generators:
        fixture = gen.with_name(gen.name.removeprefix("gen_").removesuffix(".py") + ".txt")
        run = subprocess.run([sys.executable, str(gen)], capture_output=True, text=True)
        if run.returncode != 0:
            print(f"FAIL {gen} exited {run.returncode}:\n{run.stderr}")
            failed = True
            continue
        diffs = list(differences(parse(fixture.read_text()), parse(run.stdout)))
        print(f"{'FAIL' if diffs else 'ok  '} {fixture}")
        for d in diffs[:20]:
            print(f"       {d}")
        failed |= bool(diffs)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
