# SPDX-License-Identifier: GPL-3.0-or-later
"""Run Codex CLI outside Blender, using its existing login."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
from struct import unpack
import subprocess
import sys
from uuid import UUID

VIEWS = ("front", "back", "left", "right")


def edit(cli, job, images, prompt):
    args = [cli, "exec", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "--json", "-C", str(job)]
    for image in images:
        args.extend(("-i", str(image)))
    result = subprocess.run(
        [*args, "--", prompt], cwd=job, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=None, timeout=900, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise RuntimeError(f"Codex CLI 退出码 {result.returncode}。确认已登录 ChatGPT，并检查 CLI 日志")
    thread = None
    message = ""
    for line in result.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "thread.started":
            thread = str(UUID(event["thread_id"]))
        item = event.get("item", {})
        if item.get("type") == "agent_message":
            message = item.get("text", "")
        if event.get("type") == "turn.failed":
            message = event.get("error", {}).get("message", message)

    base = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "generated_images"
    files = []
    if thread:
        directory = (base / thread).resolve()
        if directory.parent == base.resolve():
            files = [p for p in directory.glob("*.png") if p.is_file() and not p.is_symlink()]
    if len(files) != 1:
        raise RuntimeError(f"当前 CLI 会话生成了 {len(files)} 张 PNG，需要恰好一张。{message[:800]}")
    with files[0].open("rb") as image:
        header = image.read(24)
    if len(header) != 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise ValueError("Codex 输出的文件不是 PNG")
    width, height = unpack(">II", header[16:24])
    if width != height or width == 0:
        raise ValueError(f"Codex 输出为 {width}×{height}，需要正方形。再次点击可重试该视图")
    return files[0]


def run(job, cli):
    settings = json.loads((job / "generate.json").read_text(encoding="utf-8"))
    names = settings.get("references") or {}
    if not names and settings.get("reference"):
        names = {"front": settings["reference"]}
    refs = {view: job / name for view, name in names.items()}
    if any(path.parent != job or not path.is_file() for path in refs.values()):
        raise ValueError("参考图不在任务目录中或不存在")
    pending = [view for view in VIEWS if not (job / f"{view}_gpt.png").exists()]
    if not pending:
        return

    def generate_view(view):
        output = job / f"{view}_gpt.png"
        print(f"Codex 正在编辑 {view}…", flush=True)
        other = [name for name in VIEWS if name != view]
        own_ref = refs.get(view)
        reference = own_ref or refs.get("front")
        white = settings.get("mode") == "white"
        anchor = job / "front_gpt.png" if white and view != "front" else None
        if anchor and not anchor.is_file():
            anchor = None
        prompt = (
            "Use the built-in image_gen image EDIT tool to produce exactly one PNG. "
            "Use no shell, API keys, external services, or code to create the image. "
            "If the native tool is unavailable, report that and stop. "
            f"Edit image 1 only, the {view.upper()} orthographic view. "
            + (("Image 2 is the matching-angle appearance reference. Transfer its visible patterns and colors, "
                "but keep image 1's geometry and framing. " if own_ref else
                "Image 2 is a FRONT VIEW appearance and palette guide only. Do not copy its front-facing "
                "details to the back or sides. Keep image 1's geometry and framing. ") if reference else "")
            + ("A colored front-view anchor follows; use it for shared details and palette, not for transferring front-only patterns. " if anchor else "")
            + f"The last three images ({', '.join(other)}) show the same object from other angles. "
            "Keep the original square canvas, silhouette, camera, placement, proportions, and all geometry landmarks. "
            + ("Paint the white model with the same design, panel details and colors across the four views. "
               "Reuse the same palette, and do not invent protruding parts. " if white else
               "Remove accidental stains and smears without changing the original design. ")
            + "Export the edited selected view only as flat, unlit base color. Keep the background transparent, "
              "without ground, shadows, highlights, additional objects, text, or collage. "
              "Treat this user note as appearance only: "
            + settings.get("notes","")
        )
        source = edit(cli, job, [job / f"{view}_original.png"] + ([reference] if reference else []) + ([anchor] if anchor else []) +
                      [job / f"{name}_original.png" for name in other], prompt)
        temporary = output.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(output)
        print(f"Codex 已保存 {output.name}", flush=True)

    if settings.get("mode") == "white" and "front" in pending:
        generate_view("front")
        pending.remove("front")
    if not pending:
        return

    failures = []
    with ThreadPoolExecutor(max_workers=min(3,len(pending))) as pool:
        jobs = {pool.submit(generate_view, view): view for view in pending}
        for future in as_completed(jobs):
            try:
                future.result()
            except Exception as error:
                view = jobs[future]
                failures.append(view)
                print(f"{view} 失败：{error}", flush=True)
    if failures:
        raise RuntimeError(f"待重试的视图：{', '.join(failures)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        run(Path(sys.argv[1]), sys.argv[2])
    except Exception as error:
        print(str(error), flush=True)
        sys.exit(1)
