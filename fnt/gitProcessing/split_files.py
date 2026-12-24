"""Split files that are too large for GitHub into parts.

Used by the launcher's File Splitter and by Data Transfer. A table (.csv, .tsv)
is cut between rows and every part starts with the header, so each part can be
read by itself; the bytes of a row are copied as they are, whatever its
delimiter or encoding. Any other file is cut at a fixed number of bytes and
has to be put back together first.
"""

import os
import re

TABLES = (".csv", ".tsv")


def _records(f):
    """The records of a table as bytes. A quoted field may hold line breaks, so
    a record ends at the first line end outside quotes."""
    rec = b""
    for line in f:
        rec += line
        if rec.count(b'"') % 2 == 0:
            yield rec
            rec = b""
    if rec:
        yield rec


def existing_parts(path, dest_dir=None):
    """Parts of this file from an earlier split."""
    folder = dest_dir or os.path.dirname(path) or "."
    base, ext = os.path.splitext(os.path.basename(path))
    pat = re.compile(re.escape(base) + r"\.part\d{3,}" + re.escape(ext) + r"\Z")
    return sorted(os.path.join(folder, n) for n in os.listdir(folder)
                  if pat.match(n))


def split_file(path, max_bytes, dest_dir=None, overwrite=False, log=print):
    """Split ``path`` into parts of at most ``max_bytes``. Returns their paths.

    The parts and a ``.split_info.txt`` go beside the file, or into
    ``dest_dir``. The file itself is not touched. Raises FileExistsError if
    parts of it are already there, unless ``overwrite``.
    """
    folder = dest_dir or os.path.dirname(path) or "."
    base, ext = os.path.splitext(os.path.basename(path))
    old = existing_parts(path, folder)
    if old and not overwrite:
        raise FileExistsError(
            f"{len(old)} part(s) of {os.path.basename(path)} are already in "
            f"{folder}")
    for p in old:
        os.remove(p)
    table = ext.lower() in TABLES
    parts, rows = [], 0

    def save(chunk):
        part = os.path.join(folder, f"{base}.part{len(parts) + 1:03d}{ext}")
        with open(part, "wb") as f:
            f.write(chunk)
        parts.append(part)
        log(f"  {os.path.basename(part)} ({len(chunk) / 1024 / 1024:.1f} MB)")

    with open(path, "rb") as f:
        if table:
            records = _records(f)
            header = next(records, b"")
            chunk, n = bytearray(header), 0
            for rec in records:
                if n and len(chunk) + len(rec) > max_bytes:
                    save(chunk)
                    chunk, n = bytearray(header), 0
                chunk += rec
                n += 1
                rows += 1
            if n or not parts:
                save(chunk)
        else:
            while True:
                chunk = f.read(max_bytes)
                if not chunk:
                    break
                save(chunk)
    size = os.path.getsize(path)
    with open(os.path.join(folder, f"{base}.split_info.txt"), "w",
              encoding="utf-8") as f:
        f.write(f"Original file: {os.path.basename(path)}\n"
                f"Original size: {size} bytes ({size / 1024 / 1024:.1f} MB)\n"
                f"Parts: {len(parts)}\n")
        if table:
            f.write(f"Rows: {rows:,}\n\n"
                    "Every part starts with the header and can be read alone.\n"
                    "To join them: pandas.concat() in Python, rbind() in R.\n")
        else:
            f.write("\nTo put the file back together, join the parts in order:\n"
                    f"  Windows: copy /b {base}.part*{ext} {base}{ext}\n"
                    f"  Mac, Linux: cat {base}.part*{ext} > {base}{ext}\n")
    return parts
