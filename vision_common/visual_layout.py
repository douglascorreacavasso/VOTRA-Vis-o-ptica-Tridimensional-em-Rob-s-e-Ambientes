"""Conservative visual layout candidates, not verified semantic understanding."""
import cv2
import numpy as np

def groups(mask):
    ids=np.flatnonzero(mask)
    if not len(ids):return []
    return [int(round(float(a.mean()))) for a in np.split(ids,np.where(np.diff(ids)>1)[0]+1)]

def words_in(words,box):
    x,y,w,h=box;out=[]
    for item in words:
        a,b,c,d=item["bbox_px"];cx=a+c/2;cy=b+d/2
        if x<=cx<x+w and y<=cy<y+h:out.append(item)
    return sorted(out,key=lambda r:(r["bbox_px"][1],r["bbox_px"][0]))

def analyze_region(bgr,box,ocr):
    x,y,w,h=map(int,box)
    if w<40 or h<40 or x<0 or y<0 or x+w>bgr.shape[1] or y+h>bgr.shape[0]:
        return dict(kind="unknown",reason="invalid_or_small_region",semantic_verified=False)
    g=cv2.cvtColor(bgr[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
    scale=min(1.,960/max(w,h));g=cv2.resize(g,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    H,W=g.shape
    if float(g.std())<4:return dict(kind="unknown",semantic_verified=False,reason="low_contrast")
    # Invert dark backgrounds; isolate long straight strokes.
    typ=cv2.THRESH_BINARY_INV if np.median(g)>127 else cv2.THRESH_BINARY
    _,bw=cv2.threshold(g,0,255,typ|cv2.THRESH_OTSU)
    horizontal=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((1,max(12,W//5)),np.uint8))
    vertical=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((max(12,H//5),1),np.uint8))
    ys=groups(np.mean(horizontal>0,axis=1)>=.55)
    xs=groups(np.mean(vertical>0,axis=0)>=.55)
    words=words_in(ocr.get("words",[]),box) if ocr.get("status")=="ok" else []
    base=dict(semantic_verified=False,review_required=True,ocr_status=ocr.get("status","unknown"),
              labels=[r["text"] for r in words][:100],coordinate_space="source_image_px")
    # Require a complete ruled grid with visible intersections. No inference of merged cells.
    if 3<=len(xs)<=13 and 3<=len(ys)<=31 and min(np.diff(xs))>=8 and min(np.diff(ys))>=8:
        checks=[]
        for yy in ys:
            for xx in xs:
                a,b=max(0,yy-2),min(H,yy+3);c,d=max(0,xx-2),min(W,xx+3)
                checks.append(bool(horizontal[a:b,c:d].any() and vertical[a:b,c:d].any()))
        # Require every cell boundary to be continuous inside the detected grid.
        edges=[float((horizontal[yy, xs[0]:xs[-1]+1]>0).mean()) for yy in ys]
        edges.extend(float((vertical[ys[0]:ys[-1]+1,xx]>0).mean()) for xx in xs)
        if all(checks) and min(edges)>=.9:
            gx=[x+round(v*w/W) for v in xs];gy=[y+round(v*h/H) for v in ys]
            cells=[]
            for a,b in zip(gy,gy[1:]):
                row=[]
                for c,d in zip(gx,gx[1:]):
                    rect=[c,a,d-c,b-a];items=words_in(words,rect)
                    row.append(dict(bbox_px=rect,text=" ".join(r["text"] for r in items),
                                    ocr_word_count=len(items)))
                cells.append(row)
            return dict(base,kind="ruled_table_candidate",rows=len(cells),columns=len(cells[0]),cells=cells,
                        values_verified=False,blank_cells_mean_unknown=True)
    # Chart evidence: near-orthogonal axes, plus at least three bars sharing a baseline.
    # Bars are pixel geometry only; do not invent scales, units, or numerical values.
    bottom=[v for v in ys if .55*H<=v<.98*H];left=[v for v in xs if .02*W<v<=.35*W]
    if bottom and left:
        by=max(bottom);lx=min(left)
        ink=bw.copy();ink[horizontal>0]=0;ink[vertical>0]=0
        # Recover solid bars from original mask, excluding thin axes and border.
        inner=bw.copy();inner[:,:lx+4]=0;inner[by-1:,:]=0;inner[:3,:]=0;inner[:,-3:]=0
        inner=cv2.morphologyEx(inner,cv2.MORPH_OPEN,np.ones((max(3,H//45),max(3,W//65)),np.uint8))
        n,_,stats,_=cv2.connectedComponentsWithStats(inner,8);bars=[]
        for a,b,c,d,area in stats[1:]:
            if c>=max(5,W//45) and d>=max(8,H//10) and c<=W*.3 and abs(int(b+d)-by)<=max(7,H*.05) and area/(c*d)>=.78:
                bars.append([x+round(a*w/W),y+round(b*h/H),round(c*w/W),round(d*h/H)])
        if 3<=len(bars)<=30:
            return dict(base,kind="bar_chart_candidate",bars_px=sorted(bars),axis_origin_px=[x+round(lx*w/W),y+round(by*h/H)],values_verified=False)
    # Rectangular nodes with text and connected strokes: diagram-like only.
    contours,_=cv2.findContours(bw,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE);nodes=[]
    for contour in contours:
        a,b,c,d=cv2.boundingRect(contour);area=c*d
        if not (.015*W*H<=area<=.25*W*H and c>=20 and d>=14):continue
        approx=cv2.approxPolyDP(contour,.025*cv2.arcLength(contour,True),True)
        if len(approx)!=4 or not cv2.isContourConvex(approx):continue
        rect=[x+round(a*w/W),y+round(b*h/H),round(c*w/W),round(d*h/H)]
        if not words_in(words,rect):continue
        if any(abs(rect[0]-r[0])+abs(rect[1]-r[1])+abs(rect[2]-r[2])+abs(rect[3]-r[3])<16 for r in nodes):continue
        nodes.append(rect)
    if 3<=len(nodes)<=30:
        return dict(base,kind="diagram_candidate",nodes_px=sorted(nodes),relationships_verified=False)
    return dict(base,kind="unknown",reason="insufficient_geometric_evidence")
