"""用法 python summarize.py Efficient_SID_nine_OAC_288groups_9c3a7e.zip [输出目录]"""
from pathlib import Path
import io, csv, json, hashlib, zipfile, sys
import numpy as np
from PIL import Image
z=zipfile.ZipFile(sys.argv[1])
dest=Path(sys.argv[2]) if len(sys.argv)>2 else Path('.')
dest.mkdir(exist_ok=True,parents=True)
cfg=json.loads(z.read('experiment.json'))
runs=list(csv.DictReader(io.StringIO(z.read('runs.csv').decode('utf-8-sig'))))
lookup={(r['case'],int(r['seed']),r['arm']):r for r in runs}
assert len(lookup)==len(runs)==864 and len(set(cfg['seeds']))==32
def save(name,rows):
    with (dest/name).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
stats=[]
for case,(width,height) in cfg['input_wh'].items():
    for arm in 'OAC':
        samples=[]; times=[]; peaks=[]; tv=[]
        for seed in cfg['seeds']:
            r=lookup[case,seed,arm]
            assert r['method']==cfg['labels'][arm] and int(r['steps'])==15
            im=Image.open(io.BytesIO(z.read(r['output']))).convert('RGB')
            assert im.size==(width*3//2,height) and hashlib.sha256(im.tobytes()).hexdigest()==r['rgb']
            x=np.asarray(im,dtype=np.int16)
            tv.append(sum(np.abs(np.diff(x,axis=k)).mean() for k in [0,1])/2)
            samples.append(x)
            times.append(float(r['seconds']))
            peaks.append(int(r['peak_mib']))
        # 每个像素独立排序，求所有无序对绝对差之和。第 i 项在 i 对中作为较大数。
        n=len(samples)
        ordered=np.sort(np.stack(samples),axis=0).reshape(n,-1)
        diff=(2*np.arange(n)-n+1)@ordered.sum(axis=1,dtype=np.int64)
        D=diff/(n*(n-1)/2)/ordered.shape[1]
        stats.append(dict(case=case,arm=arm,n=n,seed_MAE=D,neighbor_difference=np.mean(tv),
                          mean_s=np.mean(times),median_s=np.median(times),max_MiB=max(peaks)))
save('nine_summary.csv',stats)
save('runs.csv',runs)
print('Verified',len(runs),'outputs')
