"""Check that every relative Markdown link in a release folder points at a file in it.

Usage: python check-package-links.py <package folder>

The README and docs link to each other with relative paths. A link to a file the
zip doesn't contain works on GitHub but is dead for someone reading the unzipped
download, so the release workflow runs this on each package before zipping it.
Web links, anchors within a page and links inside code blocks are ignored.
"""
import pathlib
import re
import sys
import urllib.parse

LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
FENCE = re.compile(r"^\s*(```|~~~)")


def links(text):
    in_code = False
    for number, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            in_code = not in_code
            continue
        if in_code:
            continue
        line = re.sub(r"`[^`]*`", "", line)  # inline code
        for match in LINK.finditer(line):
            yield number, match.group(1)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = pathlib.Path(sys.argv[1]).resolve()
    if not root.is_dir():
        sys.exit(f"{root} is not a folder")
    broken = []
    checked = 0
    for md in sorted(root.rglob("*.md")):
        for number, target in links(md.read_text(encoding="utf-8", errors="replace")):
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
                continue  # https:, mailto:, same-page anchor
            path = urllib.parse.unquote(target.split("#", 1)[0])
            checked += 1
            resolved = (md.parent / path).resolve()
            if not resolved.exists() or root not in (resolved, *resolved.parents):
                broken.append(f"{md.relative_to(root)}:{number}: {target}")
    for line in broken:
        print(f"broken link: {line}")
    print(f"{checked} relative links checked in {root.name}, {len(broken)} broken")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
