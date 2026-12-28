"""Dense full-person crops and conservative per-snapshot assignment. Run from repo root."""
import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from cv.crop_people import full_box, iou
from cv.aray_track import track

def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def write(p, rows):
    with p.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def key(r):
    return r['video_id'], r['snapshot_id'], int(r['person_idx'])

def anchors():
    rows=[json.loads(s) for s in Path('results/cls-siglip-separate.jsonl').read_text().splitlines()]
    keys=set(map(key,rows))
    if len(keys)!=len(rows) or len(keys)!=303:
        raise ValueError('Unexpected test keys')
    for name in ('aray','aigerim','saniya'):
        with open('eval/gold_real/gold_people_'+name+'.csv',encoding='utf-8-sig') as f:
            if set(map(key,csv.DictReader(f)))!=keys:
                raise ValueError(name)
    return rows

def match(doc, rows, counts):
    by_time=defaultdict(list)
    for r in rows:
        by_time[int(r['snapshot_id'].split('_')[1])*30].append(r)
    out=[]
    for t, group in sorted(by_time.items()):
        pts={}
        for tr in doc['tracks']:
            near=min(tr['points'],key=lambda p:abs(p['t']-t))
            if abs(near['t']-t)<=.21:
                pts[tr['track_id']]=near
        ids=list(pts)
        n,m=len(group),len(ids)
        matrix=np.zeros((n,m+n))
        for i,r in enumerate(group):
            for j,tid in enumerate(ids):
                matrix[i,j]=iou(r['box'],pts[tid]['bbox'])
        for i,j in zip(*linear_sum_assignment(np.where(matrix>=.5,matrix,0), maximize=True)):
            r=group[i]
            score=matrix[i,j]
            tid=ids[j] if score>=.5 else None
            status='unmatched'
            if tid is not None:
                other=max(np.delete(matrix[i],j).max(initial=0),np.delete(matrix[:,j],i).max(initial=0))
                status='review' if score-other<.10 else ('matched' if counts.get(tid,0) else 'no_crop')
            out.append(dict(video_id=r['video_id'],snapshot_id=r['snapshot_id'],person_idx=r['person_idx'],
                track_id=tid,t=t,track_t=pts[tid]['t'] if tid else None,iou=round(float(score),4) if tid else None,
                status=status,n_crops=counts.get(tid,0),gold_box=json.dumps(r['box'])))
    return out

def extract(video,doc,out):
    vid=doc['video_id']
    folder=out/vid/'crops'
    folder.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(video))
    W,H=doc['width'],doc['height']
    if (video.stem,cap.get(3),cap.get(4),round(cap.get(5),2))!=(vid,W,H,round(doc['fps'],2)):
        raise ValueError(video)
    tasks=defaultdict(list)
    for tr in doc['tracks']:
        for pt in tr['points']:
            tasks[pt['frame']].append((tr['track_id'],pt))
    result=[]
    last={}
    for i in range(max(tasks)+1):
        if not cap.grab():
            raise RuntimeError(f'Failed at {i}')
        if i not in tasks:
            continue
        ok,img=cap.retrieve()
        if not ok:
            raise RuntimeError(i)
        for tid,p in tasks[i]:
            if i-last.get(tid,-100000)<round(2*doc['fps']):
                continue
            x,y,X,Y=p['bbox']
            if X-x<30 or Y-y<60:
                continue
            roi=img[max(0,int(y)):int(Y),max(0,int(x)):int(X)]
            gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
            sharp=float(cv2.Laplacian(gray,cv2.CV_64F).var())
            if sharp<10:
                continue
            l,u,r,b=full_box(p['bbox'],W,H)
            cid=f'{vid}_tr{tid:05d}_f{i:06d}'
            path=folder/(cid+'.jpg')
            if not cv2.imwrite(str(path),img[u:b,l:r],[cv2.IMWRITE_JPEG_QUALITY,95]):
                raise OSError(path)
            last[tid]=i
            result.append(dict(video_id=vid,track_id=tid,crop_id=cid,t=p['t'],frame=i,
                x1=x,y1=y,x2=X,y2=Y,box=p['bbox'],box_h=round(Y-y,1),crop_box=[l,u,r,b],
                sharpness=round(sharp,2),conf=p['conf'],path=path.relative_to(out).as_posix(),kept=True))
    cap.release()
    if not result:
        raise ValueError('No usable crops')
    return result

def heatmap(doc,video,out):
    cap=cv2.VideoCapture(str(video))
    ok,img=cap.read()
    cap.release()
    if not ok:
        raise OSError(video)
    h,w=img.shape[:2]
    heat=np.zeros((h,w),np.float32)
    for tr in doc['tracks']:
        for p in tr['points']:
            x,_,X,Y=p['bbox']
            heat[min(h-1,max(0,int(Y))),min(w-1,max(0,int((x+X)/2)))]+=1
    heat=cv2.GaussianBlur(heat,(0,0),22)
    heat=np.log1p(heat*1000)
    heat/=max(1e-9,float(heat.max()))
    color=cv2.applyColorMap(np.uint8(255*heat),cv2.COLORMAP_TURBO)
    a=heat[:,:,None]*.82
    path=out/('heatmap_'+doc['video_id']+'.png')
    if not cv2.imwrite(str(path),np.uint8(img*(1-a)+color*a)):
        raise OSError(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--videos',type=Path,default=Path('data/meva'))
    p.add_argument('--out',type=Path,default=Path('data/t80'))
    p.add_argument('--weights',default='yolo11s.pt')
    a=p.parse_args()
    rows=anchors()
    test=load(Path('docs/stage4/split.json'))['test']
    if set(test)!={r['video_id'] for r in rows}:
        raise ValueError('Wrong split')
    out=a.out
    crops,links,stats=[],[],[]
    for vid in test:
        video=a.videos/(vid+'.avi')
        path=out/vid/'tracks.json'
        if not path.exists():
            track(video,path,a.weights)
        doc=load(path)
        part=extract(video,doc,out)
        heatmap(doc,video,out)
        counts=Counter(x['track_id'] for x in part)
        links+=match(doc,[r for r in rows if r['video_id']==vid],counts)
        crops+=part
        for tr in doc['tracks']:
            tid=tr['track_id']
            stats.append(dict(video_id=vid,track_id=tid,n_points=len(tr['points']),n_crops=counts.get(tid,0)))
    add_loader_keys(crops)
    write(out/'crops_index.csv',crops)
    write(out/'track_to_gold.csv',links)
    write(out/'track_counts.csv',stats)
    (out/'crops_index.json').write_text(json.dumps(crops),encoding='utf-8')
    print(len(crops),len(stats),Counter(r['status'] for r in links))
    package(out)

def add_loader_keys(crops):
    # Synthetic dense keys satisfy both inference loaders, never join these directly to gold.
    for r in crops:
        r.update(snapshot_id='dense_%06d'%r['frame'],person_idx=r['track_id'],
                 full_path='data/t80/'+r['path'])

def package(out):
    crops=load(out/'crops_index.json')
    with (out/'track_to_gold.csv').open() as f:
        links=list(csv.DictReader(f))
    if len(links)!=303 or set(map(key,links))!=set(map(key,anchors())):
        raise ValueError('Incorrect gold mapping')
    ids={(r['video_id'],r['track_id']) for r in crops}
    seen=set()
    for r in links:
        if r['track_id']:
            k=r['video_id'],int(r['track_id'])
            if (k,r['snapshot_id']) in seen or (r['status']=='matched' and k not in ids):
                raise ValueError(r)
            seen.add((k,r['snapshot_id']))
    files=['crops_index.csv','crops_index.json','track_counts.csv','track_to_gold.csv']
    files+=sorted({r['video_id']+'/tracks.json' for r in crops})
    if (out/'README.md').exists():
        files.append('README.md')
    for r in crops:
        if cv2.imread(str(out/r['path'])) is None:
            raise ValueError(r['path'])
        files.append(r['path'])
    if len(files)!=len(set(files)):
        raise ValueError('Duplicate path')
    dest=out.parent/'T80_MEVA_tracks.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(out/name,name)
    with zipfile.ZipFile(dest) as z:
        if z.testzip():
            raise OSError(dest)
    print(dest)

if __name__=='__main__':
    main()
