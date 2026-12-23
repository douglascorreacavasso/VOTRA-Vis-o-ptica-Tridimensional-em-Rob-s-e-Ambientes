"""CPU-only candidate topological contour of artificial/staged RGB arrays.
Otsu + 8-connected components; pixel-corner exterior polygons, not OpenCV pixel-center polygons.
Depth shares deliberately abstain; no semantic recognition or physical measurements.
"""
import numpy as np
from collections import deque,defaultdict
def otsu(gray):
    hist=np.bincount(gray.ravel(),minlength=256).astype(float)
    w=np.cumsum(hist);s=np.cumsum(hist*np.arange(256));total=w[-1]
    den=w*(total-w)
    score=np.zeros(256);ok=den>0
    score[ok]=(s[-1]*w[ok]-s[ok]*total)**2/den[ok]
    return int(np.argmax(score))
def components(mask):
    h,w=mask.shape;seen=np.zeros_like(mask);out=[]
    for y,x in zip(*np.nonzero(mask)):
        if seen[y,x]:continue
        q=deque([(int(y),int(x))]);seen[y,x]=True;pts=[]
        while q:
            a,b=q.popleft();pts.append((a,b))
            for da,db in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
                u,v=a+da,b+db
                if 0<=u<h and 0<=v<w and mask[u,v] and not seen[u,v]:seen[u,v]=True;q.append((u,v))
        if len(pts)<16 or len(pts)>=.95*h*w:continue
        ys,xs=np.array(pts).T;box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
        if box==[0,0,w,h]:continue
        m=np.zeros_like(mask);m[ys,xs]=True;out.append((len(pts),box,m))
    return out
def polygon(m):
    h,w=m.shape;edges=defaultdict(list)
    for y,x in zip(*np.nonzero(m)):
        x=int(x);y=int(y)
        if y==0 or not m[y-1,x]:edges[(x,y)].append((x+1,y))
        if x==w-1 or not m[y,x+1]:edges[(x+1,y)].append((x+1,y+1))
        if y==h-1 or not m[y+1,x]:edges[(x+1,y+1)].append((x,y+1))
        if x==0 or not m[y,x-1]:edges[(x,y+1)].append((x,y))
    # 8-connectivity may meet only at a pixel corner: don't claim a single contour then.
    if not edges or any(len(v)!=1 for v in edges.values()):return [],[],None,'abster_topologia_ambigua'
    loops=[]
    while edges:
        st=min(edges);q=st;loop=[]
        while q in edges:
            loop.append(q);q=edges.pop(q)[0]
            if q==st:break
        if q!=st:return [],[],None,'abster_topologia_ambigua'
        loops.append(loop)
    def area(p):return sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(p,p[1:]+p[:1]))/2
    outer=max(loops,key=lambda p:abs(area(p)))
    nodes=[]
    for i,b in enumerate(outer):
        a=outer[i-1];c=outer[(i+1)%len(outer)]
        if (b[0]-a[0])*(c[1]-b[1])!=(b[1]-a[1])*(c[0]-b[0]):nodes.append(list(b))
    return [list(p) for p in outer],nodes if len(nodes)<=64 else [],len(loops)-1,'pixel_corners' if len(nodes)<=64 else 'abster_nos_complexos'
def executar(e,p=None):
    if not isinstance(e,dict):return {'erro':'entrada objeto'}
    a=np.asarray(e.get('imagem'))
    if a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<16 or max(a.shape[:2])>128 or not np.issubdtype(a.dtype,np.number) or not np.isfinite(a).all() or (a<0).any() or (a>255).any() or (a!=np.floor(a)).any():return {'erro':'RGB inteiro 16-128'}
    gray=np.floor(a.astype(float)@np.array([.299,.587,.114])+.5).astype(np.uint8)
    if gray.min()==gray.max():return {'estado':'sem_objeto','contorno':[],'nos':[],'shares':None}
    th=gray>otsu(gray);regions=components(th)+components(~th)
    if not regions:return {'estado':'sem_objeto','contorno':[],'nos':[],'shares':None}
    regions.sort(key=lambda r:-r[0]);area,box,m=regions[0];curve,nodes,holes,status=polygon(m)
    return {'estado':'contorno_candidato' if curve else 'abster_topologia','contorno':curve,'nos':nodes,'area':area,'bbox':box,'shares':None,'contour_coordinate_system':'pixel_corner_edges','polygon_state':status,'holes_count':holes,'depth_state':'unsupported_depth_abstain' if e.get('depth') is not None else 'not_supplied'}
