"""Compatibility entry point for the shared CPU-only profile CLI."""
from scan_profiles.cli import main as main, read_bounded as read_bounded


if __name__ == "__main__":
    main()
