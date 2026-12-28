"""MEVA tracking. No annotated video. One independent ByteTrack instance per video."""
import argparse
from collections import defaultdict
from pathlib import Path
import cv2
from cv.tracks_io import save_tracks

def track(video, out, weights='yolo11s.pt', stride=15):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(video))
    fps, w, h, n = [cap.get(i) for i in (5,3,4,7)]
    if min(fps,w,h,n,stride)<=0:
        raise ValueError(video)
    tracks = defaultdict(list)
    i = 0
    while cap.grab():
        if i % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(i)
            b = model.track(frame, persist=True, tracker='bytetrack.yaml', classes=[0],
                            conf=.30, imgsz=640, verbose=False)[0].boxes
            if i == 0:
                torch.set_num_threads(2)
            if b is not None and b.id is not None:
                for tid, xy, conf in zip(b.id.int().tolist(), b.xyxy.tolist(), b.conf.tolist()):
                    tracks[tid].append(dict(t=round(i/fps,3),frame=i,
                        bbox=[round(x,1) for x in xy],conf=round(conf,3)))
            if i%300==0:
                print(video.stem, i, '/', int(n), flush=True)
        i += 1
    cap.release()
    if i < n-1 or not tracks:
        raise RuntimeError(f'Frames {i}/{n}, tracks {len(tracks)}')
    out.parent.mkdir(parents=True, exist_ok=True)
    save_tracks(out, video.stem, fps, int(w), int(h), tracks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('video',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',default='yolo11s.pt')
    a=p.parse_args()
    track(a.video,a.out,a.weights)
