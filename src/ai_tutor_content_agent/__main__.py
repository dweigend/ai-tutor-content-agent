"""Parse commands and compose the content agent's runtime services."""

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    """Parse a command and return its exit status.

    Args:
        argv: Command arguments, or None to read them from the process.

    Returns:
        Exit status 2 for a recognized command awaiting implementation.
    """
    parser = argparse.ArgumentParser(
        prog="ai-tutor-content-agent",
        description="Prepare and publish verified course bundles.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="Serve the content agent API.")
    commands.add_parser("run", help="Run a content preparation job.")
    commands.add_parser("login", help="Set up subscription credentials.")
    commands.add_parser("probe", help="Check a configured model route.")

    args = parser.parse_args(argv)
    print(f"{args.command}: not yet implemented", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
