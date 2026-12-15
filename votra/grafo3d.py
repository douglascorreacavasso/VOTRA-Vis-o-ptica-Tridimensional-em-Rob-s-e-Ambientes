"""OTA V9: conservative camera-relative spatial relations between observed regions."""
from itertools import combinations
import cv2
import numpy as np
from .visao3d import rgb_check


def build_graph(scene, *, margin_px=3, depth_gap_m=.03, near_m=.5, max_nodes=128):
    """Boxes are image-space; depth order requires separated robust Z intervals.

    IDs are local to this frame, not object identities. Absence of an edge means
    unknown, not false. No physical containment, contact, or occlusion is inferred.
    """
    if scene.get('source') not in ('photo','camera'):
        raise ValueError('Physical source required')
    if not np.isfinite([margin_px,depth_gap_m,near_m]).all() or min(margin_px,depth_gap_m)<0 or near_m<=0 or not isinstance(max_nodes,int) or not 1<=max_nodes<=512:
        raise ValueError('Invalid graph parameters')
    metric=scene.get('mode')=='metric_calibrated'
    regions=scene['regions']
    if len(regions)>max_nodes: raise OverflowError('Too many regions; filter before building graph')
    nodes=[]; edges=[]
    for i,r in enumerate(regions,1):
        box=np.asarray(r['bbox_px'],dtype=float)
        if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[:2]<0) or np.any(box[2:]<=0):
            raise ValueError('Invalid region box')
        interval=center=None
        if metric and r.get('depth_coverage') is not None and .5<=r['depth_coverage']<=1:
            z=np.asarray([r.get('depth_p10_m'),r.get('depth_p90_m')],dtype=float)
            if np.isfinite(z).all() and 0<z[0]<=z[1]: interval=z.tolist()
            c=np.asarray(r.get('center_xyz_m'),dtype=float)
            if c.shape==(3,) and np.isfinite(c).all() and c[2]>0: center=c.tolist()
        nodes.append(dict(id=i,bbox_px=box.tolist(),depth_interval_m=interval,center_xyz_m=center))
    def edge(a,b,relation,**extra):
        edges.append(dict(source=a['id'],target=b['id'],relation=relation,**extra))
    for a,b in combinations(nodes,2):
        ax,ay,aw,ah=a['bbox_px']; bx,by,bw,bh=b['bbox_px']
        if ax+aw+margin_px<=bx: edge(a,b,'left_in_image')
        elif bx+bw+margin_px<=ax: edge(b,a,'left_in_image')
        if ay+ah+margin_px<=by: edge(a,b,'above_in_image')
        elif by+bh+margin_px<=ay: edge(b,a,'above_in_image')
        overlap=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
        if overlap>0: edge(a,b,'projected_boxes_overlap',symmetric=True,intersection_over_smaller=overlap/min(aw*ah,bw*bh))
        za,zb=a['depth_interval_m'],b['depth_interval_m']
        if za is not None and zb is not None:
            front,back=(a,b) if za[1]+depth_gap_m<zb[0] else ((b,a) if zb[1]+depth_gap_m<za[0] else (None,None))
            if front is not None:
                gap=back['depth_interval_m'][0]-front['depth_interval_m'][1]
                edge(front,back,'nearer_to_camera',robust_z_gap_m=gap)
                if overlap>0: edge(front,back,'possible_occlusion',basis='box_overlap_and_separated_z')
        if a['center_xyz_m'] is not None and b['center_xyz_m'] is not None:
            d=float(np.linalg.norm(np.subtract(a['center_xyz_m'],b['center_xyz_m'])))
            edge(a,b,'centers_near' if d<=near_m else 'centers_far',symmetric=True,center_distance_m=d,threshold_m=near_m)
    return dict(coordinate_frame='camera',metric=metric,nodes=nodes,edges=edges)


def render_graph(rgb,graph):
    """Draw observed boxes and local IDs, not inferred object silhouettes."""
    rgb_check(rgb); out=rgb.copy()
    for n in graph['nodes']:
        x,y,w,h=map(int,n['bbox_px']); cv2.rectangle(out,(x,y),(x+w-1,y+h-1),(0,220,255),2)
        cv2.putText(out,str(n['id']),(x,max(15,y)),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,240,0),2)
    return out
