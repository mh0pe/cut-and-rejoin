"""wrapping.py SCROLL [processes]: which drawn surfaces lie on the wrapping of the roll, and not on papyrus. A roll is scanned in a shell, some in a thin film as well. The tracer takes that for a sheet, and the readers draw marks on it.
The public scan is read whole at an eighth of its size. Across every surface, at up to 1,500 places, the grey values are taken up to 240 voxels to both sides. A place speaks for the wrapping where nothing lies further out, and where in addition there is air right behind the surface or the surface itself is weaker than papyrus. With WHOLE of such places or more a surface counts as lying on the wrapping; from SHARE on it does in part, and its places are written down as well.
Both limits stood against a look at every surface found (29 December 2026, 83 of them): from .44 on none was plain papyrus, below it half of them were.
Written to GEO/SCROLL-wrapping.json; pieces.py leaves the first out and takes the places off the others."""
import sys,json,itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np
GEO = None
SCAN = {}
STORE='https://vesuvius-challenge-open-data.s3.amazonaws.com/'; SHARE=.2; WHOLE=.44; D=np.arange(-240,241,8.)
def whole(sc,threads=64,scan_map=None):
    "the scan at an eighth, one array; blocks the store doesn't have are empty"
    import urllib3,numcodecs
    name,l=(scan_map or SCAN)[sc]; base=f'{STORE}{sc}/volumes/{name}-masked.zarr/{l+3}/'; U=urllib3.PoolManager(maxsize=threads+2,retries=urllib3.Retry(8,backoff_factor=.3,status_forcelist=(500,502,503,504)))
    def ask(k):
        r=U.request('GET',base+k,timeout=60.)
        if r.status in(403,404): return None
        if r.status!=200: raise RuntimeError(f'{base}{k}: {r.status}')
        return r.data
    m=json.loads(ask('.zarray')); c=m['chunks'][0]; n=[-(-s//c) for s in m['shape']]; code=numcodecs.get_codec(m['compressor']) if m['compressor'] else None; assert m['chunks']==[c]*3 and m['dtype'] in('|u1','uint8'); A=np.zeros([k*c for k in n],'u1')
    def put(k):
        b=ask(m.get('dimension_separator','.').join(map(str,k)))
        if b is not None: z,y,x=(i*c for i in k); A[z:z+c,y:y+c,x:x+c]=np.frombuffer(code.decode(b) if code else b,'u1').reshape(c,c,c)
    with ThreadPoolExecutor(threads) as p: list(p.map(put,itertools.product(*map(range,n))))
    return A
def air(h,g=255):
    "h: how often every grey value occurs. The grey value between air and papyrus: where the two hills are best kept apart (Otsu). Empty places don't count, nor what is much brighter than papyrus (g: its grey value), such as minerals"
    h=np.array(h,float); h[0]=0; h[min(int(1.3*g),255)+1:]=0; w=np.cumsum(h); m=np.cumsum(h*np.arange(256)); c=(m[-1]*w/w[-1]-m)**2/np.maximum(w*(w[-1]-w),1); return int(np.flatnonzero(c>=c.max()*(1-1e-9)).mean())
def across(A,P,N):
    "P, N: places and normals in scan voxels (z y x). The grey values at the distances D along the normal"
    S=((P[:,None]+D[:,None]*N[:,None])/8).reshape(-1,3); i=np.floor(S).astype(int); f=S-i; ok=((i>=0)&(i<np.array(A.shape)-1)).all(1); o=np.zeros(len(S)); i,f=i[ok],f[ok]; v=np.zeros(len(i))
    for a,b,c in itertools.product((0,1),repeat=3): v+=(f[:,0] if a else 1-f[:,0])*(f[:,1] if b else 1-f[:,1])*(f[:,2] if c else 1-f[:,2])*A[i[:,0]+a,i[:,1]+b,i[:,2]+c]
    o[ok]=v; return o.reshape(len(P),len(D))
def speaks(o,T):
    "o: the grey values across the places of one surface. For every place: does it speak for the wrapping; is nothing further out and air right behind; is nothing further out"
    u,d,g=D>=24,D<=-24,np.abs(D)<=32; no=lambda m:(o[:,m]<T).all(1); U,V=no(u),no(d); free=(U&no(d&g))|(V&no(u&g)); return (U|V)&(free|(o[:,np.abs(D)<=8].max(1)<T)),free,U|V
def beside(o,T): "the shares of such places"; return tuple(float(x.mean()) for x in speaks(o,T))
def judge(sc,um,names,cm2,O,h,at=None,geo_dir=None):
    "O: for every surface its grey values; h: how often every grey value occurs in the scan; at: for every surface its places in the scan (z y x)"
    top=[float(np.median(o[:,np.abs(D)<=8].max(1))) for o in O]; grey=float(np.median(top)); T=air(h,grey); R=[dict(name=str(n),cm2=round(float(c),2),grey=round(t),**dict(zip(('wrapping','free','outermost'),(round(v,3) for v in beside(o,T))))) for n,c,t,o in zip(names,cm2,top,O)]; R.sort(key=lambda x:-x['wrapping']); W=[x for x in R if x['wrapping']>=WHOLE]; Q=[x for x in R if SHARE<=x['wrapping']<WHOLE]; q={x['name'] for x in Q}
    part={str(n):dict(at=np.rint(p).astype(int).tolist(),on=''.join('01'[int(v)] for v in speaks(o,T)[0])) if p is not None else {} for n,o,p in zip(names,O,at if at is not None else [None]*len(O)) if str(n) in q}
    if (geo_dir or GEO): json.dump(dict(scroll=sc,um=um,air_below=T,papyrus=round(grey),on_the_wrapping=[x['name'] for x in W],in_part=part,surfaces=R),open(f'{geo_dir or GEO}/{sc}-wrapping.json','w')); show=lambda L:f"{len(L)} cm2 {sum(x['cm2'] for x in L):.1f} {[(x['name'],x['wrapping']) for x in L]}"; print(sc,'surfaces',len(R),'cm2',round(sum(x['cm2'] for x in R)),'| on the wrapping',show(W),'| in part',show(Q),'| next below',[x['wrapping'] for x in R[len(W)+len(Q):][:3]],flush=True); return W,Q
def main(sc,procs):
    from geo import Piece,many; import pieces as PC
    G,um,_=PC.load(sc,procs,shell=True); A=whole(sc); r=np.random.default_rng(0); L=[]
    for p in many(lambda g:Piece(g['name'],g['V'],g['step']),[g for g in G if g['drawn'] is not None]):
        if len(p.rc)>=20: k=p.rc[r.choice(len(p.rc),min(1500,len(p.rc)),replace=False)]; L.append((p.name,len(p.rc)*(p.step*4*um)**2/1e8,p.P[k[:,0],k[:,1]].astype('f8'),p.n[k[:,0],k[:,1]].astype('f8')))
    N,C,X=([x[i] for x in L] for i in range(3)); O=many(lambda x:across(A,x[2],x[3]),L)
    if O: judge(sc,um,N,C,O,np.bincount(A[::3,::3,::3].ravel(),minlength=256),X)
if __name__=='__main__':
    from geo import big_pages; big_pages(); main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 16)
