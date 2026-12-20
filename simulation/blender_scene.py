"""Render exact simulated aircraft poses in a neutral 3-D simulator scene.

Blender Workbench is the renderer; this is not a recording from Gazebo.
No synthetic vehicle trajectories are created. Rotor angles are illustrative.
Run: blender -b -t 4 -P blender_scene.py -- --rollout path --mode preview
"""
import bpy
import math
import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np
from mathutils import Vector, Matrix

ROOT=Path(__file__).resolve().parent
argsv=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
ap=argparse.ArgumentParser()
ap.add_argument('--rollout',default=str(ROOT.parent/'reference/rollout.npz'))
ap.add_argument('--mode',choices=['preview','benchmark','video','frames','save','scene'],default='preview')
ap.add_argument('--output',default=str(ROOT.parent/'outputs/drone_simulation_raw.mp4'))
ap.add_argument('--second',type=float,default=38.)
ap.add_argument('--start',type=int,default=0)
ap.add_argument('--end',type=int,default=1800)
ap.add_argument('--width',type=int,default=1920)
ap.add_argument('--height',type=int,default=1080)
ap.add_argument('--aa',default='FXAA')
ap.add_argument('--save-blend',action='store_true')
ap.add_argument('--blend-output',default=str(ROOT.parent/'outputs/swarm_scene.blend'))
ap.add_argument('--seconds',type=float,default=None,help='Render/bake the first N seconds of the recorded rollout.')
args=ap.parse_args(argsv)
data=np.load(args.rollout)
positions=data['position']; rotations=data['rotation']; timeline=data['t']
duration=float(timeline[-1]) if args.seconds is None else min(float(timeline[-1]),args.seconds)
if duration <= 0:
    raise SystemExit('--seconds must be positive')
frame_count=int(round(duration*30))
args.end=min(args.end,frame_count)
obstacles=data['obstacles']

bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
for block in list(bpy.data.materials):bpy.data.materials.remove(block)
sc=bpy.context.scene
sc.render.engine='BLENDER_WORKBENCH'
sc.render.resolution_x=args.width;sc.render.resolution_y=args.height;sc.render.resolution_percentage=100
sc.render.fps=30
sc.display.render_aa=args.aa
sh=sc.display.shading
sh.light='STUDIO';sh.studiolight_rotate_z=math.radians(20)
sh.studio_light='paint.sl'
sh.color_type='MATERIAL'
sh.show_shadows=True;sh.show_cavity=False
sh.cavity_type='BOTH';sh.curvature_ridge_factor=1.25;sh.curvature_valley_factor=1.0
sh.cavity_ridge_factor=1.15;sh.cavity_valley_factor=1.0
sh.show_specular_highlight=True
sh.show_object_outline=False
sh.background_type='WORLD'
sc.world.color=(0.66,0.69,0.71)
sc.view_settings.view_transform='Standard'
sc.view_settings.look='None'
sc.view_settings.exposure=0
sc.view_settings.gamma=1
sh.show_xray=False


def mat(name,rgb):
    m=bpy.data.materials.new(name);m.diffuse_color=(*rgb,1);return m
M={
 'floor':mat('Concrete',(0.68,.70,.71)),
 'grid':mat('Grid',(0.54,.57,.59)),
 'grid_major':mat('Major grid',(0.43,.47,.50)),
 'dark':mat('Carbon frame',(.055,.065,.075)),
 'motor':mat('Aluminium motor',(.24,.27,.29)),
 'black':mat('Propeller',(.025,.03,.035)),
 'battery':mat('Battery',(.105,.125,.15)),
 'blue':mat('Front blue accent',(.07,.24,.38)),
 'red':mat('Rear red accent',(.50,.095,.075)),
 'white':mat('ID',(.88,.90,.9)),
 'rubber':mat('Rubber',(.025,.025,.025)),
 'obstacle':mat('Obstacle',(.37,.40,.43)),
 'obstacle_top':mat('Obstacle top',(.43,.46,.49)),
 'band':mat('Safety band',(.70,.51,.17)),
 'marker':mat('Takeoff markers',(.49,.53,.56)),
}


def material(obj,key):obj.data.materials.append(M[key]);return obj

def cube(name,loc,scale,key,bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1,location=loc)
    o=bpy.context.object;o.name=name;o.dimensions=scale
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    material(o,key)
    if bevel:
        mod=o.modifiers.new('Edge chamfer','BEVEL');mod.width=bevel;mod.segments=2
        bpy.context.view_layer.objects.active=o;bpy.ops.object.modifier_apply(modifier=mod.name)
    return o

def cyl(name,loc,radius,depth,key,vertices=20):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices,radius=radius,depth=depth,location=loc)
    o=bpy.context.object;o.name=name;material(o,key)
    for p in o.data.polygons:p.use_smooth=(len(p.vertices)==4)
    return o

def beam(name,a,b,width,height,key):
    a,b=Vector(a),Vector(b);mid=(a+b)/2
    o=cube(name,mid,(width,height,(b-a).length),key,0)
    o.rotation_mode='QUATERNION';o.rotation_quaternion=(b-a).to_track_quat('Z','Y')
    return o

def join_parts(parts,name):
    bpy.ops.object.select_all(action='DESELECT')
    for o in parts:o.select_set(True)
    bpy.context.view_layer.objects.active=parts[0]
    bpy.ops.object.join();o=bpy.context.object;o.name=name
    sc.cursor.location=(0,0,0);bpy.ops.object.origin_set(type='ORIGIN_CURSOR')
    return o

# Large ground plane, unobtrusive metric grid and standard simulator ground axes.
cube('Ground',(0,0,-.055),(200,200,.1),'floor')
grid=[]
for i in range(-12,13):
    key='grid_major' if i%5==0 else 'grid'
    width=.024 if i%5==0 else .014
    grid.append(cube('grid_x',(i,0,.001),(width,24,.002),key))
    grid.append(cube('grid_y',(0,i,.001),(24,width,.002),key))
join_parts(grid,'Metric floor grid')
# Low-key takeoff-pad outlines using actual initial placement.
pads=[]
for p in positions[0]:
    x,y=p[:2]
    for offset in [-.37,.37]:
        pads.append(cube('pad',(x+offset,y,.003),(.018,.74,.004),'marker'))
        pads.append(cube('pad',(x,y+offset,.003),(.74,.018,.004),'marker'))
join_parts(pads,'Start markers')

for i,obs in enumerate(obstacles):
    x,y,r,h=obs
    cyl('Obstacle_%02d'%i,(x,y,h/2),r,h,'obstacle',64)
    cyl('Obstacle_%02d_cap'%i,(x,y,h+.006),r,.012,'obstacle_top',64)
    cyl('Obstacle_%02d_band'%i,(x,y,h*.40),r+.003,.10,'band',64)
    cyl('Obstacle_%02d_base'%i,(x,y,.06),r+.06,.12,'obstacle',64)

# Vehicle geometry respects arm=.27 m and prop radius=.125 m.
# All frame components are joined into a single mesh per vehicle.
vehicles=[];props=[]
for n in range(positions.shape[1]):
    pieces=[]
    pieces.append(cube('Fuselage',(0,0,0),(.22,.16,.065),'dark',.012))
    pieces.append(cube('Battery',(0,0,.053),(.145,.105,.055),'battery',.006))
    pieces.append(cube('Battery strap',(0,0,.084),(.027,.11,.007),'dark',.002))
    pieces.append(cube('Electronics',(0,0,-.041),(.12,.09,.016),'motor',.002))
    pieces.append(cube('Front ID panel',(.072,0,.04),(.055,.115,.006),'blue',.001))
    # Small white stripe indicates the vehicle's body +x/front direction.
    pieces.append(cube('Heading stripe',(.110,0,.002),(.006,.078,.028),'white',.001))
    motors=[]
    a=.27/math.sqrt(2)
    for k,(sx,sy) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
        x,y=sx*a,sy*a
        pieces.append(beam('Carbon arm',(0,0,-.008),(x,y,-.008),.024,.024,'dark'))
        pieces.append(cyl('Motor',(x,y,.016),.034,.048,'motor'))
        pieces.append(cyl('Motor top',(x,y,.043),.027,.012,'dark'))
        pieces.append(cyl('Rotor hub',(x,y,.055),.012,.015,'motor'))
        if sx>0:pieces.append(cube('Front motor accent',(x,y,.052),(.045,.012,.005),'blue'))
        else:pieces.append(cube('Rear motor accent',(x,y,.052),(.045,.012,.005),'red'))
        # Slim, actual-size twin blade. At 30 Hz the rotation is only illustrative.
        prop=cube('Rotor_%02d_%d'%(n,k),(x,y,.064),(.25,.024,.004),'black',.007)
        # Move the mesh origin to its own rotor center, preserve child offset.
        prop.rotation_mode='XYZ'
        motors.append((prop,np.array([x,y,.064]),k))
    for x in [-.075,.075]:
        for y in [-.055,.055]:
            pieces.append(beam('Landing leg',(x,y,-.025),(x*1.25,y*1.25,-.13),.010,.010,'dark'))
            pieces.append(cube('Landing foot',(x*1.25,y*1.25,-.132),(.045,.024,.012),'rubber',.003))
    # Small antenna, not enlarged sensor geometry.
    pieces.append(cyl('Antenna',(-.07,0,.12),.004,.09,'dark',10))
    body=join_parts(pieces,'Quadrotor_%02d'%(n+1));body.rotation_mode='QUATERNION'
    vehicles.append(body)
    for prop,offset,k in motors:
        prop.parent=body;prop.location=offset
        props.append((prop,n,k))

# Fixed perspective research-simulator overview. No fabricated app chrome.
bpy.ops.object.camera_add(location=(12.8,-18.4,20.5))
cam=bpy.context.object;cam.name='Simulation_camera'
look_at=Vector((.0,.0,1.5));cam.rotation_euler=(look_at-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.type='PERSP';cam.data.lens=52.;cam.data.clip_start=.1;cam.data.clip_end=200
sc.camera=cam
bpy.context.view_layer.update()
# Check all logged aircraft envelope extents, including takeoff and landing.
projection=cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=args.width,y=args.height)
mvp=np.asarray(projection@cam.matrix_world.inverted())
probe=positions[::10].reshape(-1,3)
probe=np.concatenate([probe+offset for offset in [[0,0,0],[.45,0,0],[-.45,0,0],[0,.45,0],[0,-.45,0],[0,0,.20],[0,0,-.15]]])
clip=np.column_stack([probe,np.ones(len(probe))])@mvp.T
ndc=clip[:,:3]/clip[:,3,None]
print('CAMERA_NDC_BOUNDS',ndc.min(0).tolist(),ndc.max(0).tolist(),flush=True)

# Workbench lighting uses a studio environment and scene-space shadows.
# Additional lights are not used by this engine and are intentionally omitted.
requested_times=np.arange(frame_count)/30
right=np.minimum(np.searchsorted(timeline,requested_times),len(timeline)-1)
left=np.maximum(right-1,0)
lookup=np.where(np.abs(timeline[right]-requested_times)<np.abs(timeline[left]-requested_times),right,left)
# Decorative phase follows logged motor thrust; it is not a measured RPM.
if 'rotor_thrust' in data:
    thrust=np.maximum(data['rotor_thrust'],0.)
    # Physical model uses total hover thrust about0.45*9.81N.
    speed=85.*np.sqrt(thrust/(.45*9.81/4.))
    speed[thrust<.001]=0.
    phase=np.cumsum(speed*np.r_[0.,np.diff(timeline)][:,None,None],axis=0)
else:
    phase=np.broadcast_to(timeline[:,None,None]*85.,(len(timeline),positions.shape[1],4))

def set_frame(frame):
    idx=int(lookup[min(max(frame,0),len(lookup)-1)])
    for j,o in enumerate(vehicles):
        o.location=positions[idx,j].tolist()
        o.rotation_quaternion=Matrix(rotations[idx,j].tolist()).to_quaternion()
    for o,j,k in props:
        o.rotation_euler.z=float(phase[idx,j,k])*(1 if k%2 else -1)+k*.8
    bpy.context.view_layer.update()


def bake_animation():
    """Save ordinary F-curves; playback needs no Python handler or external log."""
    frames=np.arange(1,len(lookup)+1,dtype=np.float32)
    def make_curve(obj,path,index,values):
        obj.animation_data_create()
        if obj.animation_data.action is None:
            obj.animation_data.action=bpy.data.actions.new(obj.name+'_flight')
        curve=obj.animation_data.action.fcurves.new(data_path=path,index=index)
        curve.keyframe_points.add(len(frames))
        points=np.column_stack([frames,np.asarray(values,dtype=np.float32)])
        curve.keyframe_points.foreach_set('co',points.ravel())
        for point in curve.keyframe_points:
            point.interpolation='LINEAR'
        curve.update()
    for j,obj in enumerate(vehicles):
        for axis in range(3):
            make_curve(obj,'location',axis,positions[lookup,j,axis])
        quaternions=np.array([list(Matrix(rotations[idx,j].tolist()).to_quaternion()) for idx in lookup])
        for i in range(1,len(quaternions)):
            if np.dot(quaternions[i-1],quaternions[i])<0:
                quaternions[i]*=-1
        for axis in range(4):
            make_curve(obj,'rotation_quaternion',axis,quaternions[:,axis])
    for obj,j,k in props:
        values=phase[lookup,j,k]*(1 if k%2 else -1)+k*.8
        make_curve(obj,'rotation_euler',2,values)
    sc.frame_start=1
    sc.frame_end=len(lookup)
    sc.render.fps=30
    sc.frame_set(1)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                space=area.spaces.active
                space.shading.type='SOLID'
                space.shading.color_type='MATERIAL'
                space.shading.light='STUDIO'
                space.shading.show_shadows=True
                space.overlay.show_overlays=False
                space.region_3d.view_perspective='CAMERA'
    print('BAKED_ANIMATION',len(lookup),'frames',len(vehicles),'aircraft',flush=True)


set_frame(round(args.second*30))
if args.mode=='scene':
    bake_animation()
if args.save_blend or args.mode in ('save','scene'):
    blend_path=Path(args.blend_output).resolve()
    blend_path.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
if args.mode=='preview':
    sc.render.image_settings.file_format='PNG';sc.render.filepath=str(Path(args.output) if args.output.endswith('.png') else ROOT/'scene_preview.png')
    start=time.time();bpy.ops.render.render(write_still=True);print('PREVIEW_SECONDS',time.time()-start,flush=True)
elif args.mode=='benchmark':
    sc.render.image_settings.file_format='JPEG';sc.render.image_settings.quality=95
    for i in range(6):
        set_frame(round(args.second*30)+i)
        sc.render.filepath=str(ROOT/('scene_bench_%02d.jpg'%i))
        start=time.time();bpy.ops.render.render(write_still=True);print('FRAME_SECONDS',i,time.time()-start,flush=True)
elif args.mode=='frames':
    out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    sc.render.image_settings.file_format='JPEG';sc.render.image_settings.quality=95
    start=time.time()
    for i in range(args.start,args.end):
        set_frame(i);sc.render.filepath=str(out/('%05d.jpg'%i));bpy.ops.render.render(write_still=True)
        if i%60==0:print('PROGRESS',i,args.end,'ELAPSED',time.time()-start,flush=True)
elif args.mode=='video':
    sc.render.image_settings.file_format='FFMPEG';sc.render.ffmpeg.format='MPEG4';sc.render.ffmpeg.codec='H264';sc.render.ffmpeg.constant_rate_factor='HIGH';sc.render.ffmpeg.ffmpeg_preset='GOOD'
    sc.render.filepath=str(Path(args.output))
    sc.frame_start=args.start+1;sc.frame_end=args.end
    def advance(scene):
        set_frame(scene.frame_current-1)
        if scene.frame_current%60==0:print('PROGRESS',scene.frame_current,flush=True)
    bpy.app.handlers.frame_change_pre.clear();bpy.app.handlers.frame_change_pre.append(advance)
    bpy.ops.render.render(animation=True)
