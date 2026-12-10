# SPDX-License-Identifier: GPL-3.0-or-later
import json
import os
from pathlib import Path
from struct import pack
import subprocess
import sys

import numpy as np

from .project import VIEWS


def write_pair(path, original, candidate):
    if path.exists():
        return
    height, width = original.shape[:2]
    records, channels = bytearray(), bytearray()
    for pixels, name in ((candidate, b"GPT candidate"), (original, b"Blender original")):
        records.extend(pack(">4iH", 0, 0, height, width, 4))
        for index, channel in enumerate((0, 1, 2, -1)):
            records.extend(pack(">hI", channel, 2 + height * width))
            channels.extend(b"\0\0")
            channels.extend(np.rint(pixels[::-1, :, index] * 255).astype(np.uint8).tobytes())
        label = (bytes([len(name)]) + name).ljust((len(name) + 4) // 4 * 4, b"\0")
        extras = b"\0" * 8 + label
        records.extend(b"8BIMnorm" + bytes((255, 0, 0, 0)) + pack(">I", len(extras)) + extras)
    layers = pack(">h", -2) + records + channels
    section = pack(">I", len(layers)) + layers + pack(">I", 0)
    alpha = candidate[:, :, 3:4]
    underlying = original[:, :, 3:4] * (1 - alpha)
    merged_alpha = alpha + underlying
    mixed = candidate[:, :, :3] * alpha + original[:, :, :3] * underlying
    merged_rgb = mixed / np.maximum(merged_alpha, 1e-8)
    merged = np.concatenate((merged_rgb, merged_alpha), axis=2)
    merged = np.rint(merged[::-1].transpose(2, 0, 1) * 255).astype(np.uint8)
    profile = (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" /
               "spool" / "drivers" / "color" / "sRGB Color Space Profile.icm")
    resources = b""
    if sys.platform == "win32" and profile.is_file():
        icc = profile.read_bytes()
        resources = b"8BIM" + pack(">H2xI", 1039, len(icc)) + icc + b"\0" * (len(icc) % 2)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        output.write(pack(">4sH6xHIIHH", b"8BPS", 1, 4, height, width, 8, 3))
        output.write(pack(">II", 0, len(resources)))
        output.write(resources)
        output.write(pack(">I", len(section)))
        output.write(section)
        output.write(b"\0\0")
        output.write(merged.tobytes())
    temporary.replace(path)


def scripts(job):
    paths = json.dumps({
        "root": job.as_posix() + "/",
        "views": VIEWS,
    }, ensure_ascii=True)
    common = """#target photoshop
var job = %s;
var oldDialogs = app.displayDialogs;
app.displayDialogs = DialogModes.NO;
function openOnce(file) {
    for (var i = 0; i < app.documents.length; i++) {
        var doc = app.documents[i];
        try { if (doc.fullName.fsName === file.fsName) return doc; } catch (_) {}
    }
    return app.open(file);
}
try {
""" % paths
    finish = """
} finally {
    app.displayDialogs = oldDialogs;
}
"""
    export = """
    for (var i = 0; i < job.views.length; i++) {
        var view = job.views[i];
        var psd = new File(job.root + view + ".psd");
        if (!psd.exists) throw new Error("Missing " + psd.name);
        var doc = openOnce(psd);
        app.activeDocument = doc;
        if (doc.width.as("px") !== 1024 || doc.height.as("px") !== 1024)
            throw new Error(view + ": keep a 1024 x 1024 canvas");
        var copy = doc.duplicate(view + "_paint", true);
        try {
            copy.convertProfile("sRGB IEC61966-2.1", Intent.RELATIVECOLORIMETRIC, true, false);
            copy.saveAs(new File(job.root + view + "_paint.png"), new PNGSaveOptions(),
                        true, Extension.LOWERCASE);
        } finally {
            copy.close(SaveOptions.DONOTSAVECHANGES);
        }
    }
"""
    (job / "Export_Painted.jsx").write_text(common + export + finish, encoding="utf-8")


def open_ps(job, references, executable):
    files = [job / reference for reference in references] + [job / f"{view}.psd" for view in VIEWS]
    if executable:
        subprocess.Popen([str(executable), *(str(path) for path in files)])
    elif sys.platform == "win32":
        for path in files:
            os.startfile(path)
    else:
        raise ValueError("PSD 已生成，请在 Photoshop 中打开任务目录下的文件")


def run(job, log):
    if sys.platform != "win32":
        raise ValueError("请在 Photoshop 中通过 文件 → 脚本 → 浏览 运行 Export_Painted.jsx")
    command = """
$ErrorActionPreference = 'Stop'
try {
    $photoshop = New-Object -ComObject Photoshop.Application
    $null = $photoshop.DoJavaScriptFile($env:TRIPO_PHOTOSHOP_SCRIPT)
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
"""
    return subprocess.Popen(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        env={**os.environ, "TRIPO_PHOTOSHOP_SCRIPT": str(job / "Export_Painted.jsx")},
        stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
    )
