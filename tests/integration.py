# SPDX-License-Identifier: GPL-3.0-or-later
"""Original demo geometry and regression tests. Run through Blender."""
import bpy
import numpy as np
import sys
from pathlib import Path
from types import SimpleNamespace
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tripo_repair import export_job,bake,geometry,load_pixels,VIEWS
import tripo_repair as addon
from tripo_repair.project import project
addon.SIDE=512
d=root/'demo-private'
d.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
prefs=bpy.context
vertices=[]
faces=[]
def add_box(origin, size):
 i=len(vertices)
 x,y,z=origin
 a,b,c=(n/2 for n in size)
 vertices.extend([(x+j*a,y+k*b,z+l*c) for l in (-1,1) for k in (-1,1) for j in (-1,1)])
 faces.extend(tuple(i+k for k in face) for face in [[0,2,3,1],[4,5,7,6],[0,1,5,4],[2,6,7,3],[0,4,6,2],[1,3,7,5]])
add_box((0,0,.65),(1.05,.70,1.30))
add_box((0,.04,1.56),(.86,.60,.52))
add_box((-.65,0,.67),(.19,.38,.66))
add_box((.65,0,.67),(.19,.38,.66))
add_box((0,-.404,.83),(.53,.132,.24))
m=bpy.data.meshes.new('Original Simplebot')
m.from_pydata(vertices,[],faces);m.update()
uv=m.uv_layers.new(name="OriginalUV")
for i, polygon in enumerate(m.polygons):
 x=(i%6)/6; y=(i//6)/5
 for j,(a,b) in enumerate(((.12,.12),(.88,.12),(.88,.88),(.12,.88))):
  uv.uv[polygon.loop_indices[j]].vector=(x+a/6,y+b/5)
obj=bpy.data.objects.new('Workshop simplebot',m)
prefs.collection.objects.link(obj);prefs.view_layer.objects.active=obj;obj.select_set(True)
prefs.view_layer.update()
before=geometry(prefs,obj)[-1]
settings=SimpleNamespace(root=str(d),reference='',front='-Y',mode='white',job='')
export_job(prefs,settings)
job=Path(settings.job)
(d/'latest.txt').write_text(str(job))
assert not obj.material_slots
import json
manifest=json.loads((job/'job.json').read_text())
assert manifest['mode']=='white' and len(manifest['frames'])==4 and not manifest['references']
# Distinguish the four colors to catch mismatched cameras, visibility and UV paths.
variance=[]
colors=((.84,.18,.12),(.11,.51,.77),(.40,.61,.23),(.78,.61,.14))
for view,color in zip(VIEWS,colors):
 img=load_pixels(job/f'{view}_original.png')
 assert .12<np.mean(img[:,:,3]>.5)<.80
 variance.append(float(np.var(img[img[:,:,3]>.99,:3])))
 img[:,:,:3]=color
 out=bpy.data.images.new('Fixture color',addon.SIDE,addon.SIDE,alpha=True)
 out.pixels.foreach_set(img.ravel())
 out.filepath_raw=str(job/f'{view}_gpt.png')
 out.file_format='PNG';out.save();bpy.data.images.remove(out)
 g=job/f'{view}_gpt.png'
 g.rename(job/f'{view}_fixture.png')
assert max(variance)>.000015,variance
try:
 bake(prefs,job,manifest,512)
except ValueError as err:
 assert '缺少' in str(err),str(err)
else:
 raise AssertionError("Should reject missing photo")
for view in VIEWS:
 (job/f'{view}_fixture.png').rename(job/f'{view}_gpt.png')
report=bake(prefs,job,manifest,512)
assert geometry(prefs,obj)[-1]==before,"Geometry or UV changed"
assert obj.active_material.node_tree.nodes.get(addon.REPAIR_NODE) is not None
assert bpy.data.images.get(obj.active_material.node_tree.nodes.get(addon.REPAIR_NODE).image.name).packed_file
verts,idx,coords,_,_=geometry(prefs,obj)
pngs=[load_pixels(job/f'{name}_gpt.png') for name in VIEWS]
im,coverage=project(verts,idx,coords,manifest['frames'],pngs,512)
assert .33<coverage<.9,coverage
for i, axis in enumerate(VIEWS):
 # At least one fully covered body wall must match each unique fixture color.
 assert np.any((im[:,:,3]>.99)&(np.linalg.norm(im[:,:,:3]-colors[i],axis=2)<.08)),axis
def probe(face,u,v):
 x=((face%6)+.12+.76*u)/6
 y=((face//6)+.12+.76*v)/5
 return im[int(y*512),int(x*512),3]
assert probe(1,.5,.5)==0.0, "Top has no horizontal view and must remain unpainted"
assert probe(2,.5,.64)==0.0, "Plaque occludes the underlying front wall"
assert probe(2,.12,.50)>.99, "Same wall outside occlusion still bakes"
print('INTEGRATION OK: 4 actual Cycles white renders; direct bake without PS; geometry+UV unchanged;',report)
print('Demo:',job)

# Exercise the same settings validation and snapshot used by the render button.
from unittest.mock import patch
settings.ref_mode = 'four'
settings.reference = str(job/'front_original.png')
settings.reference_back = str(job/'back_original.png')
settings.reference_left = str(job/'left_original.png')
settings.reference_right = ''
with patch.object(addon, 'render_views') as render:
    try:
        export_job(prefs, settings)
    except ValueError as error:
        assert '右视' in str(error)
    else:
        raise AssertionError('four-view mode accepted a missing right view')
    render.assert_not_called()
    settings.reference_right = str(job/'right_original.png')
    export_job(prefs, settings)
    snapshot = Path(settings.job)
    refs = json.loads((snapshot/'job.json').read_text())['references']
    assert list(refs) == list(VIEWS)
    for view, name in refs.items():
        assert (snapshot/name).read_bytes() == (job/f'{view}_original.png').read_bytes()
    settings.ref_mode = 'front'
    export_job(prefs, settings)
    assert list(json.loads((Path(settings.job)/'job.json').read_text())['references']) == ['front']
    settings.ref_mode = 'none'
    export_job(prefs, settings)
    assert not json.loads((Path(settings.job)/'job.json').read_text())['references']
print('REFERENCE EXPORT OK: validation and reference snapshots in all three modes')
