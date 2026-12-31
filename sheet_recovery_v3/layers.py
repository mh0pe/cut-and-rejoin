"""layers.py: on which layer of papyrus does every part of a page lie? Asked of all the other pages.
A traced page can slip from one layer onto the next and run on there as if nothing had happened. The page itself hardly shows it, the pages beside it do: when a page slips by a layer, all the pages above and below it lie a layer nearer or further than before, all to the same side; when the layers only spread or close up, those above and those below move to opposite sides.
So the pages are divided into patches of about 1.5 mm; for every patch the distance to every other page along the normal is taken; and between two patches the other pages vote: the same layer, or a step. A page that runs on itself between the two is a witness, one that steps there isn't (found in rounds). Pages at the same distance are one voice, near layers count more than far ones, and what counts as a step is measured by the thickness of the layers at that place.
cut(): every page cut where it steps (strongest evidence first, no two patches kept together against stronger evidence). bond(): the same question asked of two pages that meet at a gap."""
import os,numpy as np,collections as C
from multiprocessing import get_context
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
try:
    from geo import many
except ImportError:
    def many(fn, items):
        return [fn(x) for x in items]
PATCH=160.; FAR=62.; HASH=64.; NEXT=((0,1),(1,0),(1,1),(1,-1)); WIDER=((0,2),(2,0),(2,2),(2,-2),(0,3),(3,0),(0,4),(4,0)); SMALL=.3      # voxels a patch; voxels to look up and down; neighbours on the page; cm2 under which a part isn't cut off
P=None; G=None; K=None; I=None; ROW=None; LAB=None
def grid(p):
    "the patches of a page and the sample points in them (means over about 40 x 40 voxels)"
    n=max(4,int(round(PATCH/(4*p.step)))); b=max(1,int(round(n/3))); n=3*b; H,W=p.ok.shape; h,w=-(-H//b),-(-W//b); hp,wp=h*b-H,w*b-W; o=np.pad(p.ok,((0,hp),(0,wp))); f=lambda a: np.pad(np.where(p.ok[...,None],a,0.),((0,hp),(0,wp),(0,0))).reshape(h,b,w,b,3).sum((1,3)); m=o.reshape(h,b,w,b).sum((1,3)); g=m>=.55*b*b; r,c=np.nonzero(g); X=f(p.P)[g]/m[g][:,None]; N=f(p.n)[g]; N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-6); Q=-(-w//3); R=-(-h//3); i=(r//3)*Q+c//3; cnt=np.bincount(i,minlength=R*Q)
    return dict(n=n,R=R,Q=Q,X=X.astype('f4'),N=N.astype('f4'),i=i,cnt=cnt,ok=cnt>=4)
def keys(X): c=np.floor(X/HASH).astype('i8')+8; return (c[:,0]<<42)|(c[:,1]<<21)|c[:,2]
D27=np.array([(a<<42)+(b<<21)+c for a in(-1,0,1) for b in(-1,0,1) for c in(-1,0,1)],'i8')
def _occ(i): k=np.unique(keys(G[i]['X'])) if len(G[i]['X']) else np.zeros(0,'i8'); return i,np.unique((k[:,None]+D27[None]).ravel())
def foot(X,N,c,far=FAR):
    "distance along N to page c, and the cell of c there"
    t=c.tree(); d,j=t.query(X,distance_upper_bound=far); m=np.flatnonzero(np.isfinite(d))
    if not len(m): return m,m,np.zeros(0)
    x,n,j=X[m],N[m],j[m]; h=((c.X[j]-x)*n).sum(1)
    for _ in range(2): d2,j2=t.query(x+h[:,None]*n,distance_upper_bound=12.); q=np.isfinite(d2); j[q]=j2[q]; h=((c.X[j]-x)*n).sum(1)
    e=c.X[j]-x; lat2=(e*e).sum(1)-h*h; q=(lat2<=81)&(np.abs(h)<=60); return m[q],j[q],h[q]
def _rows(k):
    "for page k: patch, other page, that page's patch there, distance, sample points, spread"
    g=G[k]; X,N=g['X'].astype('f8'),g['N'].astype('f8'); e=[np.zeros(0,'i4')]*3+[np.zeros(0,'f4')]*3
    if len(X)<4: return k,e
    z=keys(X); u,inv=np.unique(z,return_inverse=True); a=np.searchsorted(K,u,'left'); m=np.searchsorted(K,u,'right')-a; E=np.cumsum(m); at=np.arange(E[-1])-np.repeat(E-m,m)+np.repeat(a,m); gr=np.repeat(np.arange(len(u)),m); cc=I[at]; by=np.argsort(inv,kind='stable'); st=np.searchsorted(inv[by],np.arange(len(u)+1)); o=np.argsort(cc,kind='stable'); cc,gr=cc[o],gr[o]; cut_=np.flatnonzero(np.r_[True,cc[1:]!=cc[:-1],True]); out=[]
    for x,y in zip(cut_[:-1],cut_[1:]):
        c=int(cc[x])
        if c==k: continue
        s=np.concatenate([by[st[q]:st[q+1]] for q in gr[x:y]]); m_,j,h=foot(X[s],N[s],P[c])
        if len(m_)<3: continue
        i=g['i'][s[m_]]; o=np.lexsort((h,i)); i,h,j=i[o],h[o],j[o]; b=np.flatnonzero(np.r_[True,i[1:]!=i[:-1],True]); n=np.diff(b); w=n>=3; b0,n=b[:-1][w],n[w]
        if not len(n): continue
        md=b0+n//2; rc=P[c].rc[j[md]]//G[c]['n']; out.append((i[b0],np.full(len(n),c),rc[:,0]*G[c]['Q']+rc[:,1],h[md],n,h[b0+(3*n)//4]-h[b0+n//4]))
    if not out: return k,e
    return k,[np.concatenate([v[q] for v in out]).astype(t) for q,t in enumerate(('i4','i4','i4','f4','f4','f4'))]
def heights(pieces,procs):
    "all pages against all: G the patches, ROW the distances"
    global P,G,K,I,ROW
    P=pieces; many(lambda p:p.tree(),[p for p in P if len(p.X)]); G=many(grid,P); oc=many(_occ,range(len(P))); pool=lambda: get_context('fork').Pool(procs)
    K=np.concatenate([o for _,o in oc]); I=np.concatenate([np.full(len(o),i,'i4') for i,o in oc]); o=np.argsort(K,kind='stable'); K,I=K[o],I[o]
    with pool() as q: r=dict(q.imap_unordered(_rows,sorted(range(len(P)),key=lambda i:-len(G[i]['X'])),chunksize=1))
    ROW=[r[i] for i in range(len(P))]; K=I=None
def table(k,own=False):
    "page k's distances as a table, patch by page; the witness's own part there (its label); the pages of the columns. own: the page itself as a column of noughts"
    i,c,f,h,n,sp=ROW[k]; g=G[k]; m=g['R']*g['Q']; ok=(sp<=10)&(n>=3); i,c,f,h=i[ok],c[ok],f[ok],h[ok]; cs=np.unique(np.r_[c,k] if own else c); q=np.searchsorted(cs,c); T=np.full((m,len(cs)),np.nan,'f4'); L=np.full(T.shape,-1,'i4'); T[i,q]=h; L[i,q]=0
    if LAB is not None:
        for x in np.unique(q): z=q==x; L[i[z],x]=LAB[cs[x]][f[z]]
    if own: x=np.searchsorted(cs,k); T[g['ok'],x]=0.; L[g['ok'],x]=0
    return T,L,cs
def thick(T):
    "the thickness of a layer at every patch: the middle distance from one page to the next that isn't the same surface"
    if not T.shape[1]: return np.full(len(T),15.,'f4')
    s=np.sort(np.c_[T,np.where(np.isfinite(T).any(1),0.,np.nan)],1); d=np.diff(s,axis=1); d[~(d>=5.5)]=np.nan; import warnings
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); t=np.nanmedian(d,1)
    return np.clip(np.where(np.isfinite(t),t,15.),8.,30.)
def vote(a,b,la,lb,t):
    """a, b: distances of the same other pages from the one place and from the other (pairs x pages); la, lb: those pages' own parts there; t: thickness of a layer. Returns for every pair the votes for 'same layer', for a step up, for a step down, and how many layers spoke"""
    s=b-a; far=np.minimum(np.abs(a),np.abs(b)); g=np.isfinite(s)&(la==lb)&(la>=0); lo=(np.maximum(3.,.3*t)[:,None]+.12*far); hi=(np.maximum(5.5,.6*t)[:,None]+.12*far); z=np.abs(np.where(g,s,1e3)); same=g&(z<=lo); up=g&(z>=hi)&(np.where(g,s,0)>0); dn=g&(z>=hi)&(np.where(g,s,0)<0); m=np.where(g,np.where(np.abs(a)<np.abs(b),a,b),0.); q=np.rint(np.nan_to_num(m)/6.).astype(int); V=np.zeros((4,len(a)))
    for x in range(-10,11):
        e=g&(q==x); n=e.sum(1); r=n>0
        if not r.any(): continue
        w=np.where(r,np.minimum(1.,.6+.2*n)/(1+abs(6*x)/20.),0.)/np.maximum(n,1); V[0]+=w*(e&same).sum(1); V[1]+=w*(e&up).sum(1); V[2]+=w*(e&dn).sum(1); V[3]+=r
    return V
def score(V): return V[0]+np.minimum(V[1],V[2])-np.abs(V[1]-V[2])
def pairs(g,off):
    R,Q=g['R'],g['Q']; A=np.arange(R*Q).reshape(R,Q); dr,dc=off; a=A[:R-dr,max(0,-dc):Q-max(0,dc)].ravel(); b=A[dr:,max(0,dc):Q+min(0,dc)].ravel()
    if len(a)!=len(b): return np.zeros(0,int),np.zeros(0,int)
    o=g['ok'][a]&g['ok'][b]; return a[o],b[o]
def divide(edges,m):
    "strongest first: an edge that holds joins two parts unless something stronger keeps them apart (mutex watershed)"
    up=list(range(m)); foe=[None]*m
    def root(x):
        while up[x]!=x: up[x]=up[up[x]]; x=up[x]
        return x
    for w,a,b in edges:
        a,b=root(a),root(b)
        if a==b: continue
        if w>0:
            if foe[a] and b in foe[a]: continue
            fa,fb=foe[a] or set(),foe[b] or set()
            if len(fa)<len(fb): a,b,fa,fb=b,a,fb,fa
            up[b]=a
            for x in fb: foe[x].discard(b); foe[x].add(a); fa.add(x)
            foe[a]=fa or None; foe[b]=None
        else:
            if foe[a] is None: foe[a]=set()
            if foe[b] is None: foe[b]=set()
            foe[a].add(b); foe[b].add(a)
    return [root(x) for x in range(m)]
HOLD=.4; NO=.6; OVER=.2                                                     # what the page's own running on counts, beside the votes; from where on a step is told; the same over a hole
def _cut(k):
    g=G[k]; m=g['R']*g['Q']; lab=np.full(m,-1,'i4')
    if not g['ok'].any(): return k,lab,[0]*5
    T,L,_=table(k); t=thick(T); E=[]; st=[0]*5; link=C.Counter()
    for off in NEXT+WIDER:
        a,b=pairs(g,off)
        if not len(a): continue
        s=score(vote(T[a],T[b],L[a],L[b],(t[a]+t[b])/2)); nx=off in NEXT; h=s+(HOLD if nx else 0.)
        if nx: q=h>0; E+=list(zip(h[q].tolist(),a[q].tolist(),b[q].tolist())); st[0]+=len(a); st[1]+=int((s<-NO).sum()); [link.update({(x,y):z}) for x,y,z in zip(a.tolist(),b.tolist(),h.tolist())]
        else:                                                               # over a hole in the page: kept together unless the others object
            n_=max(abs(off[0]),abs(off[1])); d_=off[0]//n_*g['Q']+(off[1]>0)-(off[1]<0) if off[0] else 1; e=np.all([~g['ok'][a+x*d_] for x in range(1,n_)],0); q=e&(s+OVER>0); E+=list(zip(((s+OVER)*.8)[q].tolist(),a[q].tolist(),b[q].tolist())); st[2]+=int(e.sum()); st[3]+=int((e&(s<-NO)).sum()); st[4]+=int((e&(s>NO)).sum()); [link.setdefault((x,y),z) for x,y,z in zip(a[q].tolist(),b[q].tolist(),(s+OVER)[q].tolist())]
        q=s<-NO; E+=list(zip(s[q].tolist(),a[q].tolist(),b[q].tolist()))
    E.sort(key=lambda e:-abs(e[0])); r=np.array(divide(E,m)); r[~g['ok']]=-1; u,inv,n=np.unique(r,return_inverse=True,return_counts=True); cm=n*(g['n']*4*P[k].step*UM)**2/1e8; big={int(x) for x,c in zip(u,cm) if x>=0 and c>=SMALL}
    if not big: big={int(u[u>=0][np.argmax(n[u>=0])])}
    # small parts go to the neighbour that holds them best
    for _ in range(60):
        B=C.defaultdict(float); done=True
        for (x,y),z in link.items():
            for p,q in((r[x],r[y]),(r[y],r[x])):
                if p!=q and p not in big and q in big: B[int(p),int(q)]+=z+2.
        best={}
        for (p,q),z in B.items():
            if p not in best or z>best[p][1]: best[p]=(q,z)
        for p,(q,_) in best.items(): r[r==p]=q; done=False
        if done: break
    r[(r>=0)&~np.isin(r,list(big))]=-1; u=[x for x,_ in C.Counter(r[r>=0].tolist()).most_common()]
    for n_,x in enumerate(u): lab[r==x]=n_
    return k,lab,st
UM=None
def cut(pieces,um,procs,rounds=3,say=print):
    "labels of all patches of all pages, 0 the largest part. Leaves G, ROW, LAB filled"
    global LAB,UM
    UM=um; LAB=None; heights(pieces,procs)
    for r in range(rounds):
        with get_context('fork').Pool(procs) as q: R=list(q.imap_unordered(_cut,range(len(P)),chunksize=4))
        old=LAB; LAB=[None]*len(P)
        for k,l,_ in R: LAB[k]=l
        same=np.mean([float((a==b).mean()) for a,b in zip(old,LAB)]) if old else 0.; say('round',r+1,': pages in one piece',sum(int(l.max(initial=-1))<=0 for l in LAB),'cut',sum(int(l.max(initial=-1))>0 for l in LAB),'into',sum(int(l.max(initial=-1))+1 for l in LAB if l.max(initial=-1)>0),'| neighbouring patches',sum(x[2][0] for x in R),'with a step between them',sum(x[2][1] for x in R),'| over a hole',sum(x[2][2] for x in R),'a step',sum(x[2][3] for x in R),'none',sum(x[2][4] for x in R),'| as before',round(same,4))
        if same>.9995: break
    return LAB
def masks(k,rim=3):
    "the cells of every part of page k; along a cut a strip of rim cells on either side goes to nobody"
    g=G[k]; l=LAB[k].reshape(g['R'],g['Q']); H,W=P[k].ok.shape; n=int(l.max(initial=-1))+1
    if n<=1: return [None]
    f=np.repeat(np.repeat(l,g['n'],0),g['n'],1)[:H,:W]
    if (f<0).any() and (f>=0).any(): i=ndi.distance_transform_edt(f<0,return_distances=False,return_indices=True); d=ndi.distance_transform_edt(f<0); f=np.where((f<0)&(d<=g['n']),f[tuple(i)],f)
    e=np.zeros((H,W),bool); e[1:]|=f[1:]!=f[:-1]; e[:-1]|=f[1:]!=f[:-1]; e[:,1:]|=f[:,1:]!=f[:,:-1]; e[:,:-1]|=f[:,1:]!=f[:,:-1]; e=ndi.binary_dilation(e,iterations=rim) if rim>0 else e; return [(f==x)&~e for x in range(n)]
WHO=None
def parts(A,rim=3):
    """the list of pieces after the cut: a page that steps becomes several pieces (name, name#2, name#3 ...). WHO tells for every piece which page and which part of it"""
    global WHO
    import hashlib
    def one(k):
        a=A[k]; M=masks(k,rim); B=[]
        if M[0] is None: return [(a,(k,0))]
        for x,m in enumerate(M):
            if m.sum()<60: continue
            V=np.where(m[...,None],a['V'],np.nan).astype('f4'); r,c=np.flatnonzero(m.any(1)),np.flatnonzero(m.any(0)); q=np.s_[max(r[0]-2,0):r[-1]+3,max(c[0]-2,0):c[-1]+3]; V=V[q]; b=dict(a,name=a['name'] if x==0 else f"{a['name']}#{x+1}",V=V.copy(),part=(x+1,len(M)),corner=(q[0].start,q[1].start),digest=hashlib.blake2b(V.tobytes(),digest_size=12).hexdigest()); b.pop('grown',None)
            if 'at' in a: b['at']=np.where(m[...,None],a['at'],np.nan).astype('f4')[q].copy()
            B.append((b,(k,x)))
        return B
    B=[x for y in many(one,range(len(A))) for x in y]; WHO=[w for _,w in B]; return [b for b,_ in B]
def _bond(a):
    "k, l, and the places where they meet (l's page, k's page, map pixels), l's turn and place on k's page"
    pk,pl,q,R,t,ck_,cl_=a; (k,kx),(l,lx)=WHO[pk],WHO[pl]; mm=1000/(4*UM); o=dict(ki=pk,li=pl,score=None,votes=None,n=0,pairs=0,spoke=0.,good=0.,bad=0.,layer=None); gk,gl=G[k],G[l]
    def near(g,p,x,lab,part,co): z=np.flatnonzero(g['ok']&(lab==part)) if lab is not None else np.flatnonzero(g['ok']); c=np.stack(np.divmod(z,g['Q']),1); y=((c+.5)*g['n']-np.array(co))*p.step; d=cKDTree(x).query(y)[0]/mm if len(y) else np.zeros(0); w=d<=4.5; return z[w],y[w],d[w]
    ik,yk,dk=near(gk,P[k],q[:,2:4],LAB[k] if LAB else None,kx,ck_); il,yl,dl=near(gl,P[l],q[:,:2],LAB[l] if LAB else None,lx,cl_)
    if not len(ik) or not len(il): return o
    Tk,Lk,ck=table(k,True); Tl,Ll,cl=table(l,True); cs=np.union1d(ck,cl); f=lambda T,c,i,v: np.where(np.isin(cs,c)[None],T[i][:,np.minimum(np.searchsorted(c,cs),len(c)-1)],v); tk,tl=thick(Tk),thick(Tl); z=yl@R.T+t; d=np.linalg.norm(yk[:,None]-z[None],axis=2)/mm; u,v=np.nonzero((d<=6.)&(d>=1.)); 
    if not len(u): return o
    if len(u)>4000: s=np.random.default_rng(0).choice(len(u),4000,False); u,v=u[s],v[s]
    V=vote(f(Tk,ck,ik,np.nan)[u],f(Tl,cl,il,np.nan)[v],f(Lk,ck,ik,-1)[u],f(Ll,cl,il,-1)[v],(tk[ik[u]]+tl[il[v]])/2); s=score(V); g=V[3]>=1; w=1/(1+d[u,v]); o.update(n=int(g.sum()),pairs=len(u),spoke=round(float(g.mean()),3))
    if g.any(): W_=w[g]/w[g].sum(); o.update(score=round(float((s[g]*W_).sum()),3),votes=[round(float((V[x][g]*W_).sum()),3) for x in range(4)],good=round(float(((s[g]>.3)*W_).sum()),3),bad=round(float(((s[g]<-.3)*W_).sum()),3),layer=round(float(np.median((tk[ik[u]]+tl[il[v]])/2)),1))
    return o
def bond(J,procs):
    with get_context('fork').Pool(procs) as q: return list(q.imap_unordered(_bond,J,chunksize=2))
