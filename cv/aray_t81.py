"""Local Scene A only. Pixel heuristic. Never changes team handoff files."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def save(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def classify(before, after, mask):
    # Absolute difference detects change. Edge density gives a tentative direction.
    if before is None or after is None or mask.sum()<100:
        return 'uncertain'
    a,b=[cv2.GaussianBlur(x,(5,5),0).astype(np.float32) for x in (before,after)]
    d=b-a
    changed=mask & (np.abs(d-np.median(d[mask]))>=25)
    if changed.sum()<max(40,mask.sum()*.01):
        return 'none'
    if changed.sum()>mask.sum()*.50:
        return 'uncertain'
    roi=mask & (cv2.dilate(changed.astype('uint8'),np.ones((5,5),np.uint8))>0)
    edges=[np.mean(cv2.Canny(x.astype('uint8'),45,110)[roi]>0) for x in (a,b)]
    delta=edges[1]-edges[0]
    return 'put_down' if delta>.015 else 'pick_up' if delta<-.015 else 'uncertain'

def run(video,tracks,zones,events,gold,out,scene_alias=None):
    tr,zz,cv,g=[read(x) for x in (tracks,zones,events,gold)]
    if scene_alias:
        if tr['video_id']!=scene_alias or video.stem!=scene_alias or cv['video_id']!=g['video_id']:
            raise ValueError('Check the confirmed scene alias and merged handoff IDs')
        tr=dict(tr,video_id=cv['video_id'])
    if len({x['video_id'] for x in (tr,cv,g)})!=1:
        raise ValueError('video_id mismatch')
    cap=cv2.VideoCapture(str(video))
    W,H,fps,n=[cap.get(i) for i in (3,4,5,7)]
    if not cap.isOpened() or (W,H)!=(zz['width'],zz['height']) or (W,H)!=(tr['width'],tr['height']) or abs(fps-tr['fps'])>.05:
        raise ValueError('Video geometry or FPS mismatch')
    if not scene_alias and video.stem!=tr['video_id']:
        raise ValueError('Use the original video with the same stem as tracks.video_id')
    cand=[e for e in cv['events'] if e['event_type']=='pickup_or_put_candidate']
    if not cand:
        raise ValueError('No candidates')
    dwells=[e for e in cv['events'] if e['event_type']=='dwell_in_zone']
    tasks=defaultdict(list)
    groups=defaultdict(list)
    regions={}
    for e in cand:
        found=[d for d in dwells if (d['track_id'],d['zone_id'])==(e['track_id'],e['zone_id'])
               and d['t_start']<=e['t_start']+.01 and d['t_end']>=e['t_end']-.01]
        if len(found)!=1:
            raise ValueError('Expected one parent dwell for '+e['event_id'])
        d=found[0]
        did=d['event_id']
        groups[did].append(e)
        if did in regions:
            continue
        polys=[z['polygon'] for z in zz['zones'] if z['kind']=='object' and z['zone_id']==e['zone_id']]
        if len(polys)!=1:
            raise ValueError('Need unique object zone '+str(e['zone_id']))
        poly=np.array(polys[0],np.int32)
        x,y,w,h=cv2.boundingRect(poly)
        w,h=min(w,int(W)-x),min(h,int(H)-y)
        mask=np.zeros((h,w),np.uint8)
        cv2.fillPoly(mask,[poly-[x,y]],1)
        regions[did]=(x,y,w,h,mask.astype(bool),d)
        for side,t,sign in [('pre',d['t_start'],-1),('post',d['t_end'],1)]:
            for offset in (.4,.8,1.2):
                i=round((t+sign*offset)*fps)
                if 0<=i<n:
                    tasks[i].append((did,side))
    boxes=defaultdict(list)
    for trk in tr['tracks']:
        for p in trk['points']:
            for i in range(p['frame']-round(.10*fps),p['frame']+round(.10*fps)+1):
                if i in tasks:
                    boxes[i].append(p['bbox'])
    samples=defaultdict(list)
    for i in range(max(tasks,default=-1)+1):
        if not cap.grab():
            raise OSError(i)
        if i not in tasks:
            continue
        ok,img=cap.retrieve()
        if not ok:
            raise OSError(i)
        for did,side in tasks[i]:
            x,y,w,h,m,_=regions[did]
            part=cv2.cvtColor(img[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
            valid=m.copy()
            for l,u,r,b in boxes[i]:
                valid[max(0,int(u)-y):max(0,int(b)-y),max(0,int(l)-x):max(0,int(r)-x)]=False
            samples[did,side].append((part,valid))
    cap.release()
    preds=[]
    audit=[]
    for did,es in groups.items():
        _,_,_,_,m,d=regions[did]
        valid=m.copy()
        med=[]
        for side in ('pre','post'):
            stack=samples[did,side]
            if len(stack)<2:
                med.append(None)
                continue
            valid &= np.logical_and.reduce([v for _,v in stack])
            med.append(np.median([a for a,_ in stack],axis=0).astype('uint8'))
        result=classify(*med,valid) if valid.sum()>=.25*m.sum() else 'uncertain'
        # One prediction per visit. Preserve first-window limits in the Stage 5 comparison.
        entry=dict(es[0],t_start=min(e['t_start'] for e in es),t_end=max(e['t_end'] for e in es),
                   detected_by='pixels',vlm_status='confirmed' if result in ('pick_up','put_down') else 'rejected',
                   vlm_event_type=result if result in ('pick_up','put_down') else 'none',needs_vlm=False)
        preds.append(entry)
        audit.extend(dict(candidate=e['event_id'],visit=did,decision=result) for e in es)
    out.mkdir(parents=True,exist_ok=False)
    save(out/'gold_events_merged.json',g)
    save(out/'events_kbtu_d01_cvonly.json',cv)
    save(out/'events_kbtu_vlm_d01.json',dict(cv,events=preds,method='pixels_adapter_only'))
    save(out/'audit.json',audit)
    subprocess.run([sys.executable,'eval/evaluate_stage5_events.py','--handoff',str(out),
                    '--tolerance','3','--out',str(out/'metrics.json')],check=True)
    metrics=read(out/'metrics.json')['evaluation']
    save(out/'aggregate.json',dict(method='pixel_diff_edges',windows=len(cand),visits=len(preds),
         decisions=dict(Counter(r['decision'] for r in audit)),
         scores={k:{f:v for f,v in metrics[k].items() if f!='pairs'} for k in ('pick_up','put_down')}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for field in ('video','tracks','zones','events','gold','out'):
        p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--scene-alias',help='Confirmed video stem for a renamed local copy')
    run(**vars(p.parse_args()))
