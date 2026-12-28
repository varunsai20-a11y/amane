"""Create a reproducible source-and-lockfile archive for standalone CachyOS setup."""

import argparse
import gzip
import hashlib
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = "amane"
INSTALL_FILES = (
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "pixi.lock",
    "contrib/README.md",
    "contrib/kde/amane-activate.desktop",
    "contrib/systemd/amane-ollama.service",
    "scripts/install_linux_desktop.py",
    "scripts/compact_vrm_geometry.py",
    "scripts/migrate_vivi_vrm.py",
    "scripts/author_vivi_variants.py",
    "scripts/verify_hrnet_cpu_conversion.py",
    "scripts/package_cachyos_source.py",
    "docs/CACHYOS.md",
    "docs/ASSETS.md",
    "docs/VRM_RUNTIME.md",
    "docs/LINUX_CHARACTER_SECURITY.md",
    "docs/LINUX_MINT.md",
    "docs/L3B_ACQUISITION_REQUEST.json",
    "docs/L5_1_MCP.md",
)
SOURCE_EXTENSIONS = {".py", ".js", ".html", ".css", ".json", ".png", ".txt"}


def package_source(destination: Path) -> str:
    paths = set(INSTALL_FILES)
    for source in (ROOT / "src/amane").rglob("*"):
        if source.is_file() and (source.suffix in SOURCE_EXTENSIONS or source.name == "LICENSE"):
            paths.add(source.relative_to(ROOT).as_posix())

    with NamedTemporaryFile(dir=destination.parent, prefix=".amane-package-") as temporary:
        with gzip.GzipFile(filename="", fileobj=temporary, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                for name in sorted(paths):
                    path = ROOT / name
                    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
                        raise ValueError(f"Invalid source archive input {name!r}")
                    info = tarfile.TarInfo(f"{ARCHIVE_ROOT}/{name}")
                    info.size = path.stat().st_size
                    info.mode = 0o644
                    with path.open("rb") as stream:
                        archive.addfile(info, stream)
        temporary.flush()
        temporary.seek(0)
        sha256 = hashlib.file_digest(temporary, "sha256").hexdigest()
        os.link(temporary.name, destination)
    return sha256


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Destination archive. Existing paths are preserved.")
    args = parser.parse_args()
    print(package_source(args.archive))
