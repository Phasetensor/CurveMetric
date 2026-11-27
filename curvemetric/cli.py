import argparse
import json
from pathlib import Path

from .curve import Curve
from .report import compare, write_report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare discount curves on a common grid"
    )
    parser.add_argument(
        "input", type=Path, help="JSON with reference, candidate and grid"
    )
    parser.add_argument("output", type=Path, help="JSON, CSV or HTML report")
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding="utf8"))
        curves = [Curve(**data[k]) for k in ("reference", "candidate")]
        write_report(compare(curves[0], curves[1], data["grid"]), args.output)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
