"""Local, bounded document excerpts for explicitly selected files."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile

from amane.agent.file_access import AgentFileAccess


class DocumentExtractionError(RuntimeError):
    pass


TEXT_EXTENSIONS = frozenset({".txt", ".md", ".csv", ".tsv", ".rst"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff"})
OUTPUT_BYTES = 65536


def _sandboxed_extract(command: list[str], data: bytes) -> str:
    if sys.platform != "linux" or not all(Path(path).is_file() for path in (
        "/usr/bin/bwrap", "/usr/bin/prlimit", command[0],
    )):
        raise DocumentExtractionError("The isolated Linux document extractor is unavailable.")
    sandbox = [
        "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--setenv", "HOME", "/tmp", "--setenv", "OMP_THREAD_LIMIT", "2",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
        "--size", "16777216", "--tmpfs", "/tmp", "--dev", "/dev", "--dir", "/etc",
        "--ro-bind-try", "/etc/fonts", "/etc/fonts", "--chdir", "/tmp", "--",
        "/usr/bin/prlimit", "--as=805306368", "--cpu=6", "--fsize=65536", "--", *command,
    ]
    # Keep child output off pipes and enforce a file limit in the worker.
    with TemporaryFile() as output:
        try:
            subprocess.run(sandbox, input=data, stdout=output, stderr=subprocess.DEVNULL, timeout=9, check=True)
        except (OSError, subprocess.SubprocessError) as error:
            raise DocumentExtractionError("Document extraction failed or exceeded its limits.") from error
        output.seek(0)
        return output.read(OUTPUT_BYTES).decode("utf-8", errors="replace")


def extract_local_document(access: AgentFileAccess, path: str) -> str:
    """Read one authorized file. Return extracted text only to the caller."""
    extension = Path(path).suffix.lower()
    if extension in TEXT_EXTENSIONS:
        return access.file(path, max_read_bytes=OUTPUT_BYTES)
    if extension == ".pdf":
        command = ["/usr/bin/pdftotext", "-f", "1", "-l", "15", "-layout", "-enc", "UTF-8", "-", "-"]
    elif extension in IMAGE_EXTENSIONS:
        command = ["/usr/bin/tesseract", "stdin", "stdout", "-l", "eng"]
    else:
        raise DocumentExtractionError("Select a text file, PDF, PNG, JPEG or TIFF.")
    raw = access.file(path, max_read_bytes=4 * 1024**2, binary=True)
    return _sandboxed_extract(command, raw)
