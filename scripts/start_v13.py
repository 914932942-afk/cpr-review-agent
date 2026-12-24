"""Start the isolated MobileNetV2 profile. --weights accepts the original ZIP or PT."""
import argparse
import hashlib
import json
import sys
from tempfile import NamedTemporaryFile
from pathlib import Path
from zipfile import ZipFile

from start_v9 import ROOT, main

WEIGHT = "data/m5-mobile/student_m0_578_5c.pt"


def install_weights(source, version="v13"):
    target = ROOT / WEIGHT
    manifest = json.loads((ROOT / "profiles" / version / "pipeline-manifest.json").read_bytes())
    expected = manifest["sources"][WEIGHT]
    if source is None:
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise SystemExit("Missing or incorrect MobileNetV2 weights. Use --weights <handover.zip or .pt>")
        return
    if target.resolve() != target:
        raise SystemExit("Refusing redirected weight path")
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as z:
            info = z.getinfo(target.name)
            if info.file_size != 9168907:
                raise SystemExit("Incorrect MobileNetV2 weight size")
            data = z.read(info)
    else:
        data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit("MobileNetV2 weight checksum mismatch")
    target.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        f.write(data)
    temp = Path(f.name)
    try:
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def launch(version):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--weights", type=Path)
    args, rest = parser.parse_known_args()
    if not {"-h", "--help"}.intersection(rest):
        install_weights(args.weights, version)
    sys.argv[1:] = rest
    main(version)


if __name__ == "__main__":
    launch("v13")
