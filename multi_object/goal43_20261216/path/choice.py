"""Reconsider real render hypotheses against the observed foreground and a rigid track."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, replace
import numpy as np
from numpy.typing import NDArray
from cog4d.grounding import dense_refinement as dense
from cog4d.grounding.geometry import robust_rigid_fit
from cog4d.grounding.models import PoseState
from cog4d.grounding.visible_track import VisibleFrame

Points=NDArray[np.float64]

@dataclass(frozen=True)
class Proposal:
    pose: PoseState
    cost: float
    source: str


def path_costs(options: list[list[Proposal]], center: Points, span: float, 
               times: Points) -> list[Points]:
    """Cost of constant-velocity violations using dimensionless center and chord distances."""
    if len(times)!=len(options) or times.ndim!=1 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError("expected strictly increasing finite observation times")
    if not np.isfinite(span) or span<=0:
        raise ValueError("expected a positive object size")
    if len(options)<3:return []
    dt=np.diff(times)
    dt=dt/np.median(dt)
    feature=[]
    for group in options:
        feature.append(np.array([
            np.r_[(a.pose.translation+a.pose.rotation@center)/span, a.pose.rotation.ravel()*.2] for a in group
        ]))
    penalties=[]
    for j in range(1,len(options)-1):
        a,b,c=feature[j-1:j+2]
        prev=(b[None,:,:]-a[:,None,:])/dt[j-1]
        nxt=(c[None,:,:]-b[:,None,:])/dt[j]
        gap=np.linalg.norm(nxt[None,:,:,:]-prev[:,:,None,:],axis=-1)
        penalties.append(.012*np.minimum(1.,np.maximum(0.,gap-.025)/.25))
    return penalties


def shortest(costs: list[Points], penalties: list[Points]) -> list[int]:
    """Minimize per-observation costs plus a cost for each consecutive triple."""
    if len(penalties)!=max(0,len(costs)-2):
        raise ValueError("one penalty per observation triple required")
    if any(x.ndim!=1 or not len(x) or not np.isfinite(x).all() for x in costs):
        raise ValueError("each observation needs finite proposal costs")
    if len(costs)<3:return [int(np.argmin(v))for v in costs]
    energy=costs[0][:,None]+costs[1][None,:]
    back=[]
    for i,p in enumerate(penalties):
        if p.shape!=(*energy.shape,len(costs[i+2])) or not np.isfinite(p).all():
            raise ValueError("penalty dimensions must match adjacent observations")
        summed=energy[:,:,None]+p
        back.append(np.argmin(summed,axis=0))
        energy=np.min(summed,axis=0)+costs[i+2][None,:]
    a,b=np.unravel_index(np.argmin(energy),energy.shape)
    rev=[int(b),int(a)]
    for prev in reversed(back):rev.append(int(prev[rev[-1],rev[-2]]))
    return rev[::-1]


def proposals(surface: Points, scale: float, poses: Mapping[int,PoseState],
              frames: Mapping[int,VisibleFrame], source_cameras: Mapping[int,Points],
              source_scales: Mapping[int,float], depth_factor: float,
              huber_delta: float=.05) -> dict[int,list[Proposal]]:
    """Supply input-only mask points in camera units, excluding feature endpoints.

    Poses and scale describe a previously fitted track in the target system.
    Only rotations of the sparse fits move from source to target cameras.
    """
    from scipy.spatial import cKDTree
    if not set(poses)==set(frames)==set(source_scales)==set(source_cameras):
        raise ValueError("pose and camera keys must match")
    if not all(np.isfinite(v) and v>0 for v in (scale,depth_factor,huber_delta,*source_scales.values())):
        raise ValueError("expected positive finite scales")
    if surface.ndim!=2 or surface.shape[1]!=3 or len(surface)<4096 or not np.isfinite(surface).all():
        raise ValueError("expected at least 4096 finite surface samples")
    origin=surface.mean(axis=0)
    cloud=(surface-origin)*scale/depth_factor
    span=float(np.ptp(cloud,axis=0).max())
    if span<=1e-12:raise ValueError("degenerate surface")
    tree=cKDTree(cloud)
    result={}
    for i in sorted(poses):
        initial=poses[i];frame=frames[i]
        view=dense._view(frame,initial,cloud,span)
        group=[Proposal(initial,0.,'base')]
        result[i]=group
        if view is None:continue
        points=frame.camera_points
        valid=np.isfinite(points).all(axis=1)&(points[:,2]>0)
        held=points[valid][1024:2048]
        if len(held)<256:continue
        cam=view.camera
        rot=cam[:3,:3]
        center=rot.T@(initial.translation+initial.rotation@origin*scale-cam[:3,3])/depth_factor
        def loss(r: Points,c: Points) -> float:
            local=rot.T@r
            surface_camera=cloud[:4096]@local.T+c
            if surface_camera[:,2].min()<=0:return float("inf")
            distances=tree.query((held-c)@local)[0]
            edges=np.abs(dense._rim(surface_camera)-view.rim)*c[2]
            return float(np.minimum(distances/span,.10).mean()+.6*np.minimum(edges/span,.12).mean())
        base=loss(initial.rotation,center)
        if not np.isfinite(base):continue
        group[0]=Proposal(initial,base,'base')
        source=source_cameras[i]
        PoseState(source[:3,:3],source[:3,3])
        seen=[initial.rotation]
        for h in sorted(frame.hypotheses,key=lambda q:q.candidate_index):
            if h.frame_index!=i:raise ValueError("candidate belongs to a different frame")
            try:
                candidate=robust_rigid_fit(h.canonical_points,h.scene_points,h.weights,source_scales[i],huber_delta)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            r=source[:3,:3].T@candidate.rotation
            if any(np.trace((rot@r).T@v)>1+2*np.cos(np.deg2rad(8)) for v in seen):continue
            alt=replace(view,rotation=r,rotated=cloud[:4096]@r.T)
            fit=dense._fit(alt,cloud,tree,span,1.)
            if fit is None:continue
            rotation,xyz=fit
            seen.append(rotation)
            value=loss(rotation,xyz)
            if not np.isfinite(value) or value>1.1*base:continue
            shift=cam[:3,3]+depth_factor*(rot@xyz)-rotation@origin*scale
            group.append(Proposal(PoseState(rotation,shift),value+.035*base,h.hypothesis_sha256))
    return result
