"""Offline pose graph refinement via Open3D; requires supplied registration constraints."""
import math
import numpy as np
from .open3d_registration import _rigid

def optimize(poses, constraints, *, max_distance_m=.1, max_nodes=120):
    if type(max_nodes) is not int or not 2<=max_nodes<=500 or not math.isfinite(max_distance_m) or not .01<=max_distance_m<=.5:
        raise ValueError("Invalid optimization budget")
    if not 2<=len(poses)<=max_nodes or not 1<=len(constraints)<=max_nodes*8:
        raise ValueError("Invalid graph size")
    initial=[_rigid(p).copy() for p in poses]
    import open3d as o3d
    reg=o3d.pipelines.registration
    graph=reg.PoseGraph()
    for p in initial:graph.nodes.append(reg.PoseGraphNode(p))
    known=set();chain=set();edges=[]
    for e in constraints:
        i,j=e["source"],e["target"]; uncertain=e["uncertain"]
        if type(i) is not int or type(j) is not int or not 0<=i<j<len(initial) or (i,j) in known or type(uncertain) is not bool:
            raise ValueError("Invalid or duplicated pose constraint")
        if not uncertain:
            if j!=i+1:raise ValueError("Certain constraints must form sequential chain")
            chain.add(i)
        t=_rigid(e["source_to_target"])
        info=np.asarray(e["information"],float)
        if info.shape!=(6,6) or not np.isfinite(info).all() or not np.allclose(info,info.T,atol=1e-8):
            raise ValueError("Symmetric finite 6x6 information matrix required")
        eig=np.linalg.eigvalsh(info)
        if eig[0]<=0 or eig[-1]>1e9 or eig[-1]/eig[0]>1e8:
            raise ValueError("Well-conditioned positive definite information required")
        graph.edges.append(reg.PoseGraphEdge(i,j,t,info,uncertain))
        known.add((i,j));edges.append((i,j,t,uncertain))
    if chain!=set(range(len(initial)-1)):raise ValueError("Complete sequential registration chain required")
    # Node poses map local frame to world; constraints map source local to target local.
    def residuals(ps):
        values=[]
        for i,j,t,u in edges:
            expected=np.linalg.inv(ps[j])@ps[i]
            delta=np.linalg.inv(t)@expected
            angle=math.degrees(math.acos(float(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1))))
            values.append({"source":i,"target":j,"loop_candidate":u,"translation_residual_m":float(np.linalg.norm(delta[:3,3])),"rotation_residual_deg":angle})
        return values
    before=residuals(initial)
    reg.global_optimization(graph,reg.GlobalOptimizationLevenbergMarquardt(),
                            reg.GlobalOptimizationConvergenceCriteria(),
                            reg.GlobalOptimizationOption(max_correspondence_distance=max_distance_m,
                                                         edge_prune_threshold=.25,reference_node=0))
    result=[_rigid(n.pose).copy() for n in graph.nodes];after=residuals(result)
    if not np.allclose(initial[0],result[0],atol=1e-5):raise RuntimeError("Reference pose changed")
    return {"schema":"votra.open3d-pose-graph.v1","camera_to_world_candidates":[p.tolist() for p in result],
            "residuals_before":before,"residuals_after":after,"retained_edges":len(graph.edges),
            "loop_constraints_supplied":sum(e[3] for e in edges),"loop_detection_verified":False,
            "metric_accuracy_verified":False,"global_pose_verified":False,"robot_control_authorized":False}
