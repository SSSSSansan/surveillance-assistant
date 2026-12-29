import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from cv.aray_t80 import match
from cv.aray_t81 import classify, run

class Stage6(unittest.TestCase):
    def test_assignment(self):
        box=[0,0,60,70]
        rows=[dict(video_id='a',snapshot_id='sn_0000',person_idx=i,box=box) for i in range(2)]
        doc=dict(tracks=[dict(track_id=1,points=[dict(t=0,bbox=box)])])
        self.assertEqual(match(doc,rows[:1],{1:2})[0]['status'],'matched')
        self.assertCountEqual([x['status'] for x in match(doc,rows,{1:2})],['review','unmatched'])
        self.assertEqual(match(doc,rows[:1],{1:0})[0]['status'],'no_crop')
        doc['tracks'][0]['points'][0]['t']=10
        self.assertEqual(match(doc,rows[:1],{})[0]['status'],'unmatched')

    def test_pixels(self):
        a=np.full((100,100),30,np.uint8)
        b=a.copy()
        b[30:65,30:65]=210
        m=np.ones_like(a,bool)
        self.assertEqual(classify(a,a,m),'none')
        self.assertEqual(classify(a,b,m),'put_down')
        self.assertEqual(classify(b,a,m),'pick_up')
        self.assertEqual(classify(None,b,m),'uncertain')

    def test_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            video=root/'toy.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(100,100))
            for i in range(80):
                img=np.full((100,100,3),30,np.uint8)
                if i>=40:
                    img[30:65,30:65]=210
                writer.write(img)
            writer.release()
            def save(name,**kwargs):
                f=root/name
                f.write_text(json.dumps(dict(video_id='toy',**kwargs)))
                return f
            base=dict(track_id=1,zone_id='desk',t_start=2,t_end=6)
            out=root/'out'
            run(video,save('tracks',width=100,height=100,fps=10,tracks=[]),
                save('zones',width=100,height=100,zones=[dict(kind='object',zone_id='desk',
                  polygon=[[0,0],[99,0],[99,99],[0,99]])]),
                save('events',events=[dict(base,event_id='d',event_type='dwell_in_zone'),
                       dict(base,event_id='w',event_type='pickup_or_put_candidate')]),
                save('gold',events=[dict(event_id='g',event_type='put_down',t_start=4)]),out)
            self.assertEqual(json.loads((out/'aggregate.json').read_text())['scores']['put_down']['TP'],1)

if __name__=='__main__':
    unittest.main()
