# SPDX-License-Identifier: GPL-3.0-or-later
"""Test input order/resume with a stub. This test does not call Codex or generate images."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tripo_repair"))
import generate
with tempfile.TemporaryDirectory() as directory:
    job=Path(directory)
    (job/"generate.json").write_text(json.dumps({"reference":None,"mode":"white","notes":"amber"}))
    for view in generate.VIEWS:
        (job/f"{view}_original.png").write_bytes(b"test image")
    output=job/"fake-result.png"
    output.write_bytes(b"test image")
    calls=[]
    def fake(cli, working, images, prompt):
        assert working == job and "appearance only: amber" in prompt
        assert all(p.is_file() for p in images)
        calls.append([p.name for p in images])
        return output
    with patch.object(generate,"edit",side_effect=fake):
        generate.run(job,"fake codex")
        assert len(calls)==4 and calls[0][0]=="front_original.png"
        assert all("front_gpt.png" in entries for entries in calls[1:])
        assert {e[0] for e in calls[1:]} == {"back_original.png","left_original.png","right_original.png"}
        (job/"right_gpt.png").unlink()
        generate.run(job,"fake codex")
        assert len(calls)==5 and calls[-1][0]=="right_original.png"
    print("CODEX CONTRACT OK: front first, shared anchor, resume one missing view")

with tempfile.TemporaryDirectory() as directory:
    job = Path(directory)
    output = job / "fake-result.png"
    output.write_bytes(b"test image")
    for view in generate.VIEWS:
        (job / f"{view}_original.png").write_bytes(b"model")
        (job / f"ref_{view}.png").write_bytes(b"reference")
    def capture(cli, working, images, prompt):
        calls[images[0].stem.split("_")[0]] = (images[1].name, prompt)
        return output
    for included in (generate.VIEWS, ("front",)):
        calls = {}
        for view in generate.VIEWS:
            (job / f"{view}_gpt.png").unlink(missing_ok=True)
        options = {"references": {v: f"ref_{v}.png" for v in included}, "mode": "white"}
        (job / "generate.json").write_text(json.dumps(options))
        with patch.object(generate, "edit", side_effect=capture):
            generate.run(job, "fake codex")
        for view in generate.VIEWS:
            image, prompt = calls[view]
            assert image == f"ref_{view if view in included else 'front'}.png"
            assert ("matching-angle" if view in included else "FRONT VIEW appearance") in prompt
    print("CODEX CONTRACT OK: per-angle reference and single-front fallback")
