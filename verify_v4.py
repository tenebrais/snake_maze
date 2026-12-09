#!/usr/bin/env python3
"""Post-process actual simulated trajectories; wall checks are sampled during simulation.
The extra check treats links as radius-BODY_RADIUS capsules, excluding adjacent links.
"""
import argparse,json
from pathlib import Path
import numpy as np
from shapely.geometry import LineString
from locomotion_v1 import geometry,BODY_RADIUS,ARRIVAL_R

def verify(folder):
    p=Path(folder);s=json.loads((p/'summary.json').read_text());data=np.load(p/'traces.npz');tr=data['interface'];sp=data['spikes'];gaps=[]
    for row in tr:
        v=geometry(row[7:11],np.zeros(4))[-1];links=[LineString(v[i:i+2]) for i in range(5)]
        gaps.append(min(links[i].distance(links[j]) for i in range(5) for j in range(i+2,5))-2*BODY_RADIUS)
    results=[]
    for d in s['decision_intervals']:
        z=tr[(tr[:,0]>=d['start']-1e-8)&(tr[:,0]<=d['end']+1e-8)]
        results.append(dict(address=d['address'],spike_count=int(np.sum((sp[:,0]>d['start'])&(sp[:,0]<=d['end']))),max_sampled_position_excursion_m=float(np.max(np.linalg.norm(z[:,4:6]-z[0,4:6],axis=1))),max_abs_joint_angle_at_end_rad=float(np.max(np.abs(z[-1,7:11])))))
    out=dict(goal_reached=s['goal_reached'],route=s['route'],wall_collision_steps=s['collision_steps'],minimum_wall_clearance_m=s['minimum_body_wall_clearance_m'],self_overlap_steps=int(np.sum(np.array(gaps)<0)),minimum_nonadjacent_capsule_clearance_m=float(min(gaps)),self_geometry_samples=len(gaps),maximum_absolute_joint_angle_rad=float(np.max(np.abs(tr[:,7:11]))),maximum_sampled_decision_excursion_m=max(d['max_sampled_position_excursion_m'] for d in results),maximum_decision_end_joint_angle_rad=max(d['max_abs_joint_angle_at_end_rad'] for d in results),min_spikes_per_decision=min(d['spike_count'] for d in results),max_spikes_per_decision=max(d['spike_count'] for d in results),final_goal_distance_m=s['final_goal_distance'],goal_radius_m=ARRIVAL_R,decisions=results)
    (p/'geometry_verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='decisions'},indent=2));return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder',nargs='*',default=['.']);args=a.parse_args()
    for p in args.folder:verify(p)
