"""Make a short, offline comparison from the existing seasonal viewer."""
import json
from pathlib import Path

from kreutz import DATA


EXAMPLES = ("2024-03-21", "2026-06-30", "2026-11-22")


def examples(camera):
    by_date = {event["time"][:10]: event for event in camera["events"]}
    clips = []
    for day in EXAMPLES:
        event = by_date.get(day)
        if not event or not event["field"] or len(event["xy"]) != 6:
            raise ValueError(f"Missing C2 example for {day} in the seasonal viewer")
        clips.append({k: event[k] for k in ("times", "field", "strip", "origin", "size", "xy")})
    return dict(sun=camera["sun"], half=camera["half"], clips=clips)


def build():
    folder = DATA / "kreutz-seasons"
    source = folder / "index.html"
    if not source.exists():
        source = folder / "preview.html"
    # Reuse the same measured paths, stretches and pixels without another download.
    text = source.read_text().partition("const data = ")[2]
    camera = json.JSONDecoder().raw_decode(text)[0]["c2"]
    payload = json.dumps(examples(camera), separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace("/*CLIPS*/", payload).replace("<!--VIEWER-->", source.name)
    output = folder / "brief.html"
    output.write_text(page)
    print(output)


if __name__ == "__main__":
    build()
