"""Split the Markdown lab guides into overlapping passages with metadata."""

import os
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    id: str
    source: str
    heading: str
    text: str


def strip_code_blocks(text):
    return re.sub(r"```.*?```", " ", text, flags=re.S)


def clean_line(line):
    line = line.strip().replace("**", "").replace("`", "")
    if line.startswith("|"):
        cells = [c.strip() for c in line.strip("|").split("|")]
        cells = [c for c in cells if c and set(c) - set("-: ")]
        if not cells:
            return ""
        if len(cells) == 1:
            return cells[0]
        return f"{cells[0]}: {', '.join(cells[1:])}."
    return line


def split_sections(text):
    sections = []
    heading = ""
    body = []
    for raw in strip_code_blocks(text).splitlines():
        if raw.startswith("#"):
            if body:
                sections.append((heading, "\n".join(body)))
            heading = raw.lstrip("#").strip()
            body = []
        else:
            body.append(clean_line(raw))
    if body:
        sections.append((heading, "\n".join(body)))
    return sections


def window_words(words, size, overlap):
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than the chunk size")
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    pieces = []
    start = 0
    while True:
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += step
    return pieces


def chunk_document(text, source, chunk_size=100, overlap=20):
    stem = os.path.splitext(os.path.basename(source))[0]
    chunks = []
    for heading, body in split_sections(text):
        for piece in window_words(body.split(), chunk_size, overlap):
            if not any(ch.isalnum() for ch in piece):
                continue
            chunks.append(Chunk(id=f"{stem}#{len(chunks)}", source=source, heading=heading, text=piece))
    return chunks


def load_chunks(directory, chunk_size=100, overlap=20):
    names = sorted(n for n in os.listdir(directory) if n.endswith(".md"))
    chunks = []
    for name in names:
        path = os.path.join(directory, name)
        with open(path, encoding="utf-8") as handle:
            chunks.extend(chunk_document(handle.read(), path, chunk_size, overlap))
    return chunks
