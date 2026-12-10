# SPDX-License-Identifier: GPL-3.0-or-later
bl_info = {
    "name": "四视图白模贴图烘焙", "author": "Codex", "version": (0, 4, 3),
    "blender": (4, 3, 0), "location": "3D View > Sidebar > Tripo",
    "category": "Material",
}

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic
from uuid import uuid4

import bpy
from bpy.props import BoolProperty, PointerProperty, StringProperty, EnumProperty
from mathutils import Vector
import numpy as np

from . import photoshop
from .project import VIEWS, project

SIDE = 1024
ADDON = __package__
REPAIR_NODE = "Tripo UV Repair"
_process = None
_status = ""


def absolute(path):
    return Path(bpy.path.abspath(path)).resolve()


def target(context):
    obj = context.active_object
    if not obj or obj.type != 'MESH' or obj.mode != 'OBJECT':
        raise ValueError("请在物体模式下选中一个网格")
    return obj


def geometry(context, obj):
    depsgraph = context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    try:
        if not mesh.polygons or not mesh.uv_layers.active:
            raise ValueError("模型需要网格面和有效的活动 UV")
        mesh.calc_loop_triangles()
        coordinates = np.zeros((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", coordinates.ravel())
        matrix = np.asarray(evaluated.matrix_world)
        vertices = np.ascontiguousarray(coordinates @ matrix[:3, :3].T + matrix[:3, 3])
        indices = np.empty((len(mesh.loop_triangles), 3), np.int32)
        loops = np.empty_like(indices)
        mesh.loop_triangles.foreach_get("vertices", indices.ravel())
        mesh.loop_triangles.foreach_get("loops", loops.ravel())
        layer = mesh.uv_layers.active
        coords = np.empty((len(layer.uv), 2), np.float32)
        layer.uv.foreach_get("vector", coords.ravel())
        uv = coords[loops]
        if not np.isfinite(vertices).all() or not np.isfinite(uv).all():
            raise ValueError("网格坐标或 UV 包含无效数值")
        if uv.min() < -1e-5 or uv.max() > 0.4.30001:
            raise ValueError("当前版本仅支持单个 0–1 UV 图块")
        if np.linalg.det(matrix[:3, :3]) < 0:
            indices = indices[:, [0, 2, 1]]
            uv = uv[:, [0, 2, 1]]
        signature = hashlib.sha256()
        for array in (vertices, indices, uv):
            signature.update(array.tobytes())
        signature.update(layer.name.encode())
        return vertices, indices, uv, layer.name, signature.hexdigest()
    finally:
        evaluated.to_mesh_clear()


def surface(material):
    if not material or not material.node_tree:
        raise ValueError("每个材质槽都需要使用 Principled BSDF 或 Emission")
    tree = material.node_tree
    output = tree.get_output_node('CYCLES')
    if output != tree.get_output_node('EEVEE'):
        raise ValueError(f"材质 {material.name} 需要一个共用的 Surface 输出")
    if not output or not output.inputs['Surface'].is_linked:
        raise ValueError(f"材质 {material.name} 缺少 Surface 连接")
    shader = output.inputs['Surface'].links[0].from_node
    if shader.type not in ('BSDF_PRINCIPLED', 'EMISSION'):
        raise ValueError(f"材质 {material.name} 需直接连接 Principled BSDF 或 Emission")
    color = shader.inputs['Base Color' if shader.type == 'BSDF_PRINCIPLED' else 'Color']
    return tree, output, color


def make_frames(vertices, front):
    directions = {
        '-Y': Vector((0, -1, 0)), '+Y': Vector((0, 1, 0)),
        '-X': Vector((-1, 0, 0)), '+X': Vector((1, 0, 0)),
    }
    outward = directions[front]
    up = Vector((0, 0, 1))
    right = up.cross(outward)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    scale = float(np.ptp(vertices, axis=0).max()) * 1.15
    if scale < 1e-8:
        raise ValueError("模型尺寸太小，无法建立相机")
    return [{
        "center": center.tolist(), "scale": scale,
        "axes": [list(up.cross(axis)), list(up), list(axis)],
    } for axis in (outward, -outward, -right, right)]


def render_views(context, obj, frames, job, mode="repair"):
    scene = bpy.data.scenes.new("Tripo temporary render")
    depsgraph = context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = camera_data = proxy = camera = None
    copies = []
    try:
        mesh = bpy.data.meshes.new_from_object(
            evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
        proxy = bpy.data.objects.new("Tripo temporary mesh", mesh)
        scene.collection.objects.link(proxy)
        proxy.matrix_world = evaluated.matrix_world
        if mode == "white":
            # Restrict white shading to the disposable render mesh.
            white = bpy.data.materials.new("Four View white clay")
            copies.append(white)
            white.use_nodes = True
            tree = white.node_tree
            tree.nodes.clear()
            output = tree.nodes.new('ShaderNodeOutputMaterial')
            emission = tree.nodes.new('ShaderNodeEmission')
            geometry_node = tree.nodes.new('ShaderNodeNewGeometry')
            facing = tree.nodes.new('ShaderNodeVectorMath')
            facing.operation = 'DOT_PRODUCT'
            # Camera-facing surfaces remain bright, while shallow angles reveal the form.
            tree.links.new(geometry_node.outputs['Normal'], facing.inputs[0])
            ramp = tree.nodes.new('ShaderNodeMapRange')
            ramp.clamp = True
            ramp.inputs['From Min'].default_value = .0
            ramp.inputs['From Max'].default_value = 0.4.3
            ramp.inputs['To Min'].default_value = .26
            ramp.inputs['To Max'].default_value = .88
            tree.links.new(facing.outputs['Value'], ramp.inputs['Value'])
            orbit = tree.nodes.new('ShaderNodeVectorMath')
            orbit.operation = 'NORMALIZE'
            color = tree.nodes.new('ShaderNodeVectorMath')
            color.operation = 'ADD'
            mix = tree.nodes.new('ShaderNodeVectorMath')
            mix.operation = 'SCALE'
            mix.inputs['Scale'].default_value = .57
            lift = tree.nodes.new('ShaderNodeVectorMath')
            lift.operation = 'SCALE'
            lift.inputs[0].default_value = (0,0,1)
            lift.inputs['Scale'].default_value = .82
            tree.links.new(mix.outputs['Vector'], color.inputs[0])
            tree.links.new(lift.outputs['Vector'], color.inputs[1])
            tree.links.new(color.outputs['Vector'], orbit.inputs[0])
            tree.links.new(orbit.outputs['Vector'], facing.inputs[1])
            depth = tree.nodes.new('ShaderNodeCameraData')
            depth_ramp = tree.nodes.new('ShaderNodeMapRange')
            depth_ramp.inputs['To Min'].default_value = 0.4.3
            depth_ramp.inputs['To Max'].default_value = .66
            tree.links.new(depth.outputs['View Z Depth'], depth_ramp.inputs['Value'])
            shade = tree.nodes.new('ShaderNodeMath')
            shade.operation = 'MULTIPLY'
            tree.links.new(ramp.outputs['Result'], shade.inputs[0])
            tree.links.new(depth_ramp.outputs['Result'], shade.inputs[1])
            tree.links.new(shade.outputs[0], emission.inputs['Color'])
            tree.links.new(emission.outputs[0], output.inputs['Surface'])
            mesh.materials.clear()
            mesh.materials.append(white)
            for poly in mesh.polygons:
                poly.material_index = 0
        else:
            if not mesh.materials:
                raise ValueError("模型没有材质")
            if len(mesh.materials) != len(obj.material_slots):
                raise ValueError("修改器改变了材质槽，请先应用修改器")
            for index, slot in enumerate(evaluated.material_slots):
                surface(slot.material)
                material = slot.material.copy()
                copies.append(material)
                tree, output, color = surface(material)
                emission = tree.nodes.new('ShaderNodeEmission')
                emission.inputs['Color'].default_value = color.default_value
                if color.is_linked:
                    tree.links.new(color.links[0].from_socket, emission.inputs['Color'])
                tree.links.new(emission.outputs[0], output.inputs['Surface'])
                if output.inputs['Volume'].is_linked:
                    tree.links.remove(output.inputs['Volume'].links[0])
                if output.inputs['Displacement'].is_linked:
                    tree.links.remove(output.inputs['Displacement'].links[0])
                mesh.materials[index] = material
        camera_data = bpy.data.cameras.new("Tripo orthographic")
        camera = bpy.data.objects.new("Tripo orthographic", camera_data)
        scene.collection.objects.link(camera)
        scene.camera = camera
        scene.render.engine = 'CYCLES'
        scene.cycles.samples = 8
        scene.cycles.use_denoising = False
        scene.view_settings.view_transform = 'Standard'
        scene.render.resolution_x = scene.render.resolution_y = SIDE
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = 'PNG'
        scene.render.image_settings.color_mode = 'RGBA'
        camera_data.type = 'ORTHO'
        for name, frame in zip(VIEWS, frames):
            outward = Vector(frame["axes"][2])
            scale = frame["scale"]
            if mode == "white":
                direction = outward + Vector(frame["axes"][0]) * -.23
                mix.inputs[0].default_value = direction
                depth_ramp.inputs['From Min'].default_value = 1.5 * scale
                depth_ramp.inputs['From Max'].default_value = 2.5 * scale
            camera.location = Vector(frame["center"]) + outward * (2 * scale)
            camera.rotation_euler = (-outward).to_track_quat('-Z', 'Y').to_euler()
            camera_data.ortho_scale = scale
            camera_data.clip_start = scale * 0.01
            camera_data.clip_end = scale * 5
            scene.render.filepath = str(job / f"{name}_original.png")
            bpy.ops.render.render(scene=scene.name, write_still=True)
    finally:
        bpy.data.scenes.remove(scene)
        for item in (proxy, camera):
            if item:
                bpy.data.objects.remove(item, do_unlink=True)
        if mesh:
            bpy.data.meshes.remove(mesh)
        if camera_data:
            bpy.data.cameras.remove(camera_data)
        for material in copies:
            bpy.data.materials.remove(material)


def load_pixels(path, resize_square=False):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size
        if (width, height) != (SIDE, SIDE):
            if not resize_square or width != height or width == 0:
                raise ValueError(f"{path.name} 需要{'正方形画布' if resize_square else f'{SIDE}×{SIDE} 画布'}")
            image.scale(SIDE, SIDE)
        pixels = np.empty(SIDE * SIDE * 4, np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(SIDE, SIDE, 4)
    finally:
        bpy.data.images.remove(image)


def save_overlay(job, pixels):
    size = pixels.shape[0]
    image = bpy.data.images.new("Tripo UV", size, size, alpha=True)
    try:
        image.pixels.foreach_set(pixels.ravel())
        image.filepath_raw = str(job / f"uv_repair_{uuid4().hex[:8]}.png")
        image.file_format = 'PNG'
        image.save()
        return absolute(image.filepath_raw)
    finally:
        bpy.data.images.remove(image)


def apply_overlay(obj, uv_name, path):
    originals = [slot.material for slot in obj.material_slots]
    if not originals:
        # Add a slot only to the currently chosen object, not every linked copy.
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        material = bpy.data.materials.new("Four View Base Color")
        material.use_nodes = True
        obj.data.materials.append(material)
        originals = [material]
    for material in originals:
        if material:
            surface(material)
    image = bpy.data.images.load(str(path), check_existing=False)
    image.pack()
    updated = {}
    for material in originals:
        if material in updated:
            continue
        if material:
            copy = material.copy()
        else:
            copy = bpy.data.materials.new("Four View Base Color")
            copy.use_nodes = True
            copy.node_tree.nodes.get("Principled BSDF").inputs['Base Color'].default_value = (.8,.8,.8,1)
        tree, _, color = surface(copy)
        nodes, links = tree.nodes, tree.links
        texture = nodes.get(REPAIR_NODE)
        if texture is None:
            mapper = nodes.new('ShaderNodeUVMap')
            texture = nodes.new('ShaderNodeTexImage')
            texture.name = REPAIR_NODE
            texture.label = "Tripo 修复贴图"
            texture.extension = 'CLIP'
            blend = nodes.new('ShaderNodeMixRGB')
            blend.label = "叠加四视图修复"
            blend.inputs[1].default_value = color.default_value
            if color.is_linked:
                links.new(color.links[0].from_socket, blend.inputs[1])
            links.new(mapper.outputs['UV'], texture.inputs['Vector'])
            links.new(texture.outputs['Color'], blend.inputs[2])
            links.new(texture.outputs['Alpha'], blend.inputs[0])
            links.new(blend.outputs[0], color)
            blend.location = (color.node.location.x - 210, color.node.location.y)
            texture.location = (blend.location.x - 260, blend.location.y - 130)
            mapper.location = (texture.location.x - 210, texture.location.y)
        texture.inputs['Vector'].links[0].from_node.uv_map = uv_name
        texture.image = image
        updated[material] = copy
    for slot, material in zip(obj.material_slots, originals):
        slot.link = 'OBJECT'
        slot.material = updated[material]


def start_process(job, label, launch, on_success=None, timeout=None, progress=None):
    global _process, _status
    if _process is not None:
        raise ValueError("已有后台任务在执行")
    log_path = job / (label + ".log")
    with log_path.open("wb") as log:
        _process = launch(log)
    _status = progress() if progress else label + "…"
    started = monotonic()

    def poll():
        global _process, _status
        if _process.poll() is None:
            if timeout is None or monotonic() - started < timeout:
                if progress:
                    current = progress()
                    if current != _status:
                        _status = current
                        redraw()
                return 0.75
            _process.terminate()
            _process = None
            _status = "PS 自动导出超时，可在 PS 内运行 Export_Painted.jsx"
            redraw()
            return None
        code = _process.returncode
        _process = None
        if code:
            _status = (f"{progress()} · 再点可重试，详情见日志" if progress
                       else f"{label}失败，请看 {log_path.name}")
        else:
            _status = label + "完成"
            if on_success:
                try:
                    on_success()
                except Exception as error:
                    _status = f"GPT 完成，PS 准备失败：{error}"
        redraw()
        return None

    def redraw():
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()

    bpy.app.timers.register(poll, first_interval=0.4, persistent=True)


def python_executable():
    root = Path(sys.prefix)
    names = ("python.exe", "python3", f"python{sys.version_info.major}.{sys.version_info.minor}")
    for name in names:
        candidate = root / "bin" / name
        if candidate.is_file():
            return str(candidate)
    raise ValueError("找不到 Blender 自带的 Python 可执行文件")


def export_job(context, settings):
    obj = target(context)
    if not settings.root:
        raise ValueError("请选择输出目录")
    ref_mode = getattr(settings, "ref_mode", "front")
    fields = {"front": "reference"}
    if ref_mode == "four":
        fields.update({view: f"reference_{view}" for view in VIEWS[1:]})
    elif ref_mode == "none":
        fields.clear()
    refs = {}
    for view, field in fields.items():
        value = getattr(settings, field)
        if not value and ref_mode == "four":
            raise ValueError(f"四视图模式缺少{dict(zip(VIEWS, '前后左右'))[view]}视参考图")
        if value:
            path = absolute(value)
            if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp") or not path.is_file():
                raise ValueError("参考图必须是存在的 PNG、JPG 或 WebP 文件")
            refs[view] = path
    vertices, _, _, _, signature = geometry(context, obj)
    frames = make_frames(vertices, settings.front)
    stem = re.sub(r'[^\w-]+', '_', obj.name).strip('_')[:60] or "mesh"
    job = absolute(settings.root) / f"{stem}_{uuid4().hex[:8]}"
    job.mkdir(parents=True)
    references = {}
    for view, ref in refs.items():
        name = f"reference_{view}{ref.suffix.lower()}"
        shutil.copyfile(ref, job / name)
        references[view] = name
    render_views(context, obj, frames, job, "white")
    photoshop.scripts(job)
    manifest = {"signature": signature, "frames": frames, "references": references, "mode": "white"}
    (job / "job.json").write_text(json.dumps(manifest), encoding="utf-8")
    settings.job = str(job)


def run_generation(job, manifest, settings, preferences):
    if manifest.get("mode") == "white" and not (manifest.get("references") or manifest.get("reference") or settings.notes.strip()):
        raise ValueError("白模上色请给一张外观参考图，或填写颜色和材质说明")
    def progress():
        ready = "".join(
            label for view, label in zip(VIEWS, "前后左右")
            if (job / f"{view}_gpt.png").is_file()
        )
        return f"GPT 已完成 {len(ready)}/4" + (f"（{ready}）" if ready else "")

    global _status
    if all((job / f"{view}_gpt.png").is_file() for view in VIEWS):
        _status = "四张 Codex 贴图已就绪；请检查后点击烘焙"
        return
    cli = preferences.codex_cli
    if cli:
        cli = absolute(cli)
        if not cli.is_file() or (sys.platform == "win32" and cli.suffix.lower() != ".exe"):
            raise ValueError("请在插件偏好选择 Codex CLI 的 codex.exe")
    elif sys.platform == "win32":
        found = shutil.which("codex.exe")
        desktop = Path(os.environ.get("LOCALAPPDATA", "")) / "OpenAI" / "Codex" / "bin"
        cli = found or max(desktop.glob("*/codex.exe"), key=lambda path: path.stat().st_mtime,
                           default=None)
    else:
        cli = shutil.which("codex")
    if not cli:
        raise ValueError("找不到本地 Codex CLI。请在偏好设置选择可执行文件")
    options = {
        "reference": manifest.get("reference"), "references": manifest.get("references"),
        "notes": settings.notes,
        "mode": manifest.get("mode", "repair"),
    }
    (job / "generate.json").write_text(json.dumps(options), encoding="utf-8")
    script = Path(__file__).with_name("generate.py")
    start_process(job, "GPT 四视图", lambda log: subprocess.Popen(
        [python_executable(), str(script), str(job), str(cli)], stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    ), progress=progress)


def open_pairs(job, manifest, executable):
    global _status
    if not all((job / f"{view}_gpt.png").is_file() for view in VIEWS):
        raise ValueError("请先生成全部四张 GPT 图")
    for view in VIEWS:
        path = job / f"{view}.psd"
        if not path.exists():
            photoshop.write_pair(path, load_pixels(job / f"{view}_original.png"),
                                 load_pixels(job / f"{view}_gpt.png", resize_square=True))
    _status = "四份对照 PSD 已生成"
    app = absolute(executable) if executable else None
    photoshop.open_ps(job, list((manifest.get("references") or {}).values())
                      or ([manifest["reference"]] if manifest.get("reference") else []), app)
    _status = "四份对照 PSD 已发送到 Photoshop"


def bake(context, job, manifest, size):
    obj = target(context)
    vertices, indices, uv, uv_name, signature = geometry(context, obj)
    if signature != manifest["signature"]:
        raise ValueError("当前网格、姿态或 UV 与导出四视图时不同")
    sources = []
    for name in VIEWS:
        manual = job / f"{name}_paint.png"
        generated = job / f"{name}_gpt.png"
        chosen = manual if manual.is_file() else generated
        if not chosen.is_file():
            raise ValueError(f"缺少 {name}：先生成四张 Codex 图，或放入同名 _paint.png")
        paint = load_pixels(chosen, resize_square=(chosen == generated))
        original = load_pixels(job / f"{name}_original.png")
        # If the generated image carries its own silhouette, reject gross drift.
        # Opaque paintovers are allowed but cannot be scored with an alpha-only test.
        if np.mean(paint[:,:,3] < .25) > .025:
            a = paint[:,:,3] >= .5
            b = original[:,:,3] >= .5
            iou = np.count_nonzero(a & b) / max(1,np.count_nonzero(a | b))
            if iou < .84:
                raise ValueError(f"{chosen.name} 轮廓重合仅 {iou:.0%}；请按白模原画布对齐后重试")
        paint[:,:,3] = np.minimum(paint[:,:,3], original[:,:,3])
        sources.append(paint)
    pixels, fraction = project(vertices, indices, uv, manifest["frames"], sources, size)
    path = save_overlay(job, pixels)
    apply_overlay(obj, uv_name, path)
    return f"已应用 UV 修复图，覆盖约 {fraction:.0%} 的 UV 像素"


def launch_painter(context, job, settings, preferences):
    if sys.platform != "win32":
        raise ValueError("当前版本的应用启动仅支持 Windows")
    executable = absolute(preferences.painter)
    if not preferences.painter or not executable.is_file():
        raise ValueError("请在插件偏好中选择 Substance Painter 的 EXE")
    if settings.spp:
        path = absolute(settings.spp)
        if path.suffix.lower() != ".spp" or not path.is_file():
            raise ValueError("请选择现有的 .spp 文件")
        args = [str(path)]
    else:
        obj = target(context)
        path = job / "painter_mesh.obj"
        others = [item for item in context.selected_objects if item != obj]
        try:
            for item in others:
                item.select_set(False)
            bpy.ops.wm.obj_export(filepath=str(path), export_selected_objects=True,
                                  export_materials=True)
        finally:
            for item in others:
                item.select_set(True)
        if not path.is_file():
            raise ValueError("Painter 网格导出失败")
        args = ["--mesh", str(path)]
    subprocess.Popen([str(executable), *args])


class TRIPO_Preferences(bpy.types.AddonPreferences):
    bl_idname = ADDON

    codex_cli: StringProperty(name="Codex CLI（留空自动查找）", subtype='FILE_PATH')
    photoshop: StringProperty(name="Photoshop 程序位置", subtype='FILE_PATH',
                              description="选择 Photoshop.exe；留空使用 Windows 的默认 PSD 应用")
    painter: StringProperty(name="Substance 3D Painter 程序位置", subtype='FILE_PATH',
                            description="选择安装目录里的 Adobe Substance 3D Painter.exe，不是 .spp 项目文件")

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "codex_cli")
        photo = layout.box()
        photo.label(text="Photoshop（选用）")
        photo.prop(self, "photoshop")
        photo.label(text="选择 Photoshop.exe；留空则使用 Windows 的 PSD 默认应用")
        photo.operator("tripo.run", text="打开 PS 对照 PSD").action = "open_ps"
        photo.operator("tripo.run", text="导出 PS 当前可见图层").action = "export_ps"

        painter = layout.box()
        painter.label(text="Substance 3D Painter（选用）")
        painter.prop(self, "painter")
        painter.label(text="选择安装目录下的 Adobe Substance 3D Painter.exe")
        settings = getattr(context.scene, "tripo_repair", None)
        if settings is not None:
            painter.prop(settings, "spp", text="现有 .spp 项目（选填）")
            painter.prop(settings, "auto_painter")
            painter.operator("tripo.run", text="打开 Substance 3D Painter").action = "painter"


class TRIPO_Settings(bpy.types.PropertyGroup):
    root: StringProperty(name="输出目录", subtype='DIR_PATH')
    ref_mode: EnumProperty(name="参考图（选填）", items=[
        ("none", "无参考图", "使用文字说明提供颜色和材质"),
        ("front", "仅正视图", "以正视图为外观参考，其余角度沿用正面的设定"),
        ("four", "四视图", "为前、后、左、右分别指定一张外观参考图"),
    ], default="front")
    reference: StringProperty(name="正视图", subtype='FILE_PATH')
    reference_back: StringProperty(name="后视图", subtype='FILE_PATH')
    reference_left: StringProperty(name="左视图", subtype='FILE_PATH')
    reference_right: StringProperty(name="右视图", subtype='FILE_PATH')
    front: EnumProperty(name="模型前方", items=[
        (axis, axis, "沿 Blender 世界坐标指定模型正面")
        for axis in ("-Y", "+Y", "-X", "+X")
    ])
    job: StringProperty(name="任务目录", subtype='DIR_PATH')
    notes: StringProperty(name="颜色说明")
    spp: StringProperty(name="现有 Painter 项目（可选）", subtype='FILE_PATH')
    auto_painter: BoolProperty(name="输出四视图后启动 Painter")
    size: EnumProperty(name="UV 尺寸", items=[
        (str(n), str(n), "") for n in (1024, 2048, 4096)
    ], default='2048')


class TRIPO_Run(bpy.types.Operator):
    bl_idname = "tripo.run"
    bl_label = "Tripo 贴图修复"
    bl_options = {'REGISTER', 'UNDO'}

    action: StringProperty(options={'HIDDEN'})

    def execute(self, context):
        global _status
        if _process is not None:
            self.report({'WARNING'}, "请等待后台任务结束")
            return {'CANCELLED'}
        settings = context.scene.tripo_repair
        preferences = context.preferences.addons[ADDON].preferences
        try:
            if self.action == "render":
                export_job(context, settings)
                _status = "正交四视图已输出"
                if settings.auto_painter:
                    try:
                        launch_painter(context, absolute(settings.job), settings, preferences)
                    except (ValueError, OSError, RuntimeError) as error:
                        _status = f"四视图已输出，Painter 启动失败：{error}"
                        self.report({'WARNING'}, _status)
                return {'FINISHED'}
            if self.action == "painter" and settings.spp:
                launch_painter(context, None, settings, preferences)
                self.report({'INFO'}, "已发送 Painter 启动指令")
                return {'FINISHED'}
            if not settings.job:
                raise ValueError("请先输出四视图，或选择已有任务目录")
            job = absolute(settings.job)
            manifest = json.loads((job / "job.json").read_text(encoding="utf-8"))
            if self.action == "gpt":
                run_generation(job, manifest, settings, preferences)
            elif self.action == "open_ps":
                open_pairs(job, manifest, preferences.photoshop)
            elif self.action == "export_ps":
                if not all((job / f"{view}.psd").is_file() for view in VIEWS):
                    raise ValueError("请先生成全部四份 PSD")
                start_process(job, "PS 导出", lambda log: photoshop.run(job, log), timeout=90)
            elif self.action == "painter":
                launch_painter(context, job, settings, preferences)
                _status = "已发送 Painter 启动指令"
            elif self.action == "bake":
                _status = bake(context, job, manifest, int(settings.size))
                self.report({'INFO'}, _status)
            elif self.action == "folder":
                bpy.ops.wm.path_open(filepath=str(job))
        except Exception as error:
            _status = str(error)
            self.report({'ERROR'}, _status)
            return {'CANCELLED'}
        return {'FINISHED'}


class TRIPO_PT_panel(bpy.types.Panel):
    bl_label = "四视图贴图修复"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tripo"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.tripo_repair
        layout.prop(settings, "root")
        layout.prop(settings, "front")
        refs = layout.box()
        refs.label(text="参考图（选填）")
        refs.prop(settings, "ref_mode", text="")
        if settings.ref_mode == "four":
            for field in ("reference", "reference_back", "reference_left", "reference_right"):
                refs.prop(settings, field)
            refs.label(text="前、后、左、右各一张", icon='INFO')
        elif settings.ref_mode == "front":
            refs.prop(settings, "reference")
            refs.label(text="其他角度沿用正面配色", icon='INFO')
        else:
            refs.label(text="白模上色需填写颜色说明", icon='INFO')
        layout.separator()
        layout.operator("tripo.run", text="1. 渲染四视图", icon='RENDER_STILL').action = "render"
        layout.prop(settings, "notes")
        layout.operator("tripo.run", text="2. Codex CLI 生成四视图", icon='IMAGE_DATA').action = "gpt"
        layout.prop(settings, "size")
        layout.operator("tripo.run", text="3. 烘焙回原 UV", icon='TEXTURE').action = "bake"
        layout.separator()
        layout.prop(settings, "job")
        layout.operator("tripo.run", text="打开任务目录", icon='FILE_FOLDER').action = "folder"
        if _status:
            layout.label(text=_status[:84])


CLASSES = (TRIPO_Preferences, TRIPO_Settings, TRIPO_Run, TRIPO_PT_panel)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.tripo_repair = PointerProperty(type=TRIPO_Settings)


def unregister():
    del bpy.types.Scene.tripo_repair
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
