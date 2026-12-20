from source import *
from rim import rim
if __name__=='__main__':
    seen={};meta=[]
    for r,t,b in entries():
        meta.append(dict(**t,eligible=b is not None))
        if b is None or t['u']in seen:continue
        fits=[]
        for i,img,m,K,digest in observations(r):
            pred=rim(img,m,K)
            fits.append(dict(i=i,inputs=digest,estimate=pred))
        valid=[f['estimate']for f in fits if f['estimate']]
        print(t['u'],len(fits),len(valid),flush=True)
        if valid:
            for name in ['height','reach','radius','angle','coverage','scatter']:
                print(name,np.percentile([f[name]for f in valid],[5,25,50,75,95]),flush=True)
        seen[t['u']]=fits
    save(D/'measurement.json',dict(**header(__file__),library=sha(D/'rim.py'),inputs=sha(D/'source.py'),opencv=cv2.__version__,rows=meta,estimates=seen))
