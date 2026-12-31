"""flat.py: every input page laid out anew by the distances in the scan.
The pages the maps were drawn on aren't true everywhere: between two windows of an older joining a strip of papyrus may be squashed into a few pixels, drawn out, or shown twice. Here each page is unrolled again: neighbouring places lie as far apart on the page as they do in the scan (as near to that as a flat page allows), and where papyrus is missing the page opens by the true distance.
flatten(piece) returns the positions on the new page (a point every `step` map pixels, as before) and, for every point, the place on the old map it comes from; the maps themselves are not touched and are sampled only once, when the finished sheet is drawn.
Left out: cells squashed more than LOSS times (the reader saw letters no one can read there), and the poorer copy of papyrus that a page shows twice."""
import numpy as np,numba as nb
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
B=4; LOSS=2.5; JUMP=5.; WEAK=.03                                            # cells from node to node; squashed more than this is left out; a step longer than this many cells is a jump, nothing is shown across it; what an empty place counts
def filled(P,ok,sweeps=12):
    "the holes filled smoothly from their rims: only to say how wide a hole is"
    L=[(np.where(ok[...,None],P,0.).astype('f8'),ok.astype('f8'))]
    while min(L[-1][1].shape)>1 and not (L[-1][1]>0).all():
        p,w=L[-1]; h,k=w.shape; H,K=(h+1)//2*2,(k+1)//2*2; w2=np.zeros((H,K)); w2[:h,:k]=w; p2=np.zeros((H,K,3)); p2[:h,:k]=p*w[...,None]; s=w2.reshape(H//2,2,K//2,2).sum((1,3)); q=p2.reshape(H//2,2,K//2,2,3).sum((1,3)); L.append((q/np.maximum(s,1e-12)[...,None],(s>0).astype('f8')))
    x=L[-1][0]
    if not (L[-1][1]>0).all(): m=L[-1][1]>0; x=np.where(m[...,None],x,x[m].mean(0) if m.any() else 0.)
    for p,w in L[-2::-1]:
        h,k=w.shape; u=np.repeat(np.repeat(x,2,0),2,1)[:h,:k]; o=w>0; x=np.where(o[...,None],p,u)
        for _ in range(sweeps): e=np.pad(x,((1,1),(1,1),(0,0)),mode='edge'); y=(e[:-2,1:-1]+e[2:,1:-1]+e[1:-1,:-2]+e[1:-1,2:])/4; x=np.where(o[...,None],p,y)
    return x
def stretch(gr,gc):
    "largest and smallest stretch of the page against the scan, from the two derivatives (scan steps per page step)"
    A=(gr*gr).sum(-1); C=(gc*gc).sum(-1); D=(gr*gc).sum(-1); m=(A+C)/2; q=np.sqrt(np.maximum(((A-C)/2)**2+D*D,0)); return np.sqrt(m+q),np.sqrt(np.maximum(m-q,0))
def twice(P,ok,deep,near=6.,least=12,most=100):
    "cells that show papyrus which the same page shows a second time a few mm further on: the copy that lies nearer to a rim or a jump goes"
    rc=np.argwhere(ok); X=P[ok]; bad=np.zeros(ok.shape,bool)
    if len(X)<200: return bad
    t=cKDTree(X,leafsize=32,balanced_tree=False,compact_nodes=False); d,j=t.query(X,k=9,distance_upper_bound=near); f=np.isfinite(d); i=np.repeat(np.arange(len(X))[:,None],9,1)[f]; j=j[f]; g=np.linalg.norm(rc[i]-rc[j],axis=1); q=(g>least)&(g<most); i,j=i[q],j[q]
    if not len(i): return bad
    u,v=rc[i],rc[j]; q=deep[u[:,0],u[:,1]]<deep[v[:,0],v[:,1]]; z=u[q]; bad[z[:,0],z[:,1]]=True; lab,n=ndi.label(bad); s=np.bincount(lab.ravel(),minlength=n+1); s[0]=0; return bad&(s[lab]>=60)
def layout(P,ok,st,h,rounds=200,tol=.02):
    """page places (row, column in map pixels) of the nodes, every B cells; h: map pixels from cell to cell. As rigid as possible against the scan's own distances"""
    H,W=ok.shape; hb,wb=-(-(H-1)//B),-(-(W-1)//B); Pf=filled(P,ok); pad=lambda a: np.pad(a,((0,hb*B+1-H),(0,wb*B+1-W))+((0,0),)*(a.ndim-2),mode='edge'); Pf=pad(Pf); o=np.zeros((hb*B+1,wb*B+1),bool); o[:H,:W]=ok
    dr=Pf[1:]-Pf[:-1]; dc=Pf[:,1:]-Pf[:,:-1]; vr=o[1:]&o[:-1]; vc=o[:,1:]&o[:,:-1]; blk=lambda a: a.reshape(hb,B,wb,B,*a.shape[2:]).sum((1,3)); n1=blk(vr[:,:wb*B].astype('f8')); n2=blk(vc[:hb*B].astype('f8')); g1=blk(dr[:,:wb*B]*vr[:,:wb*B,None])/np.maximum(n1,1)[...,None]; g2=blk(dc[:hb*B]*vc[:hb*B,:,None])/np.maximum(n2,1)[...,None]; a1=blk(dr[:,:wb*B])/B/B; a2=blk(dc[:hb*B])/B/B; few=(n1<3)|(n2<3); g1=np.where(few[...,None],a1,g1)/st; g2=np.where(few[...,None],a2,g2)/st; w=np.where(few,0.,(n1+n2)/(2*B*B))
    full=w>0; some=np.add.reduceat(np.add.reduceat(o.astype('i4'),np.arange(0,hb*B,B),0),np.arange(0,wb*B,B),1)>0; act=ndi.binary_fill_holes(ndi.binary_closing(np.pad(full,16),iterations=14)[16:-16,16:-16]|full|some); w=np.where(act,w+WEAK,0.); s1,_=stretch(g1,g2); w=np.where(full&(s1>LOSS),.1,w)                 # a squashed strip holds little
    A=(g1*g1).sum(-1); C_=(g2*g2).sum(-1); D=(g1*g2).sum(-1); dt=np.sqrt(np.maximum(A*C_-D*D,1e-6)); t=np.sqrt(A+C_+2*dt); S=np.stack([np.stack([(A+dt)/t,D/t],-1),np.stack([D/t,(C_+dt)/t],-1)],-2)          # the page's ideal derivative, up to a turn
    I=np.arange((hb+1)*(wb+1)).reshape(hb+1,wb+1); bi,bj=np.nonzero(act); a,b,c,d=I[bi,bj],I[bi,bj+1],I[bi+1,bj],I[bi+1,bj+1]; wt=w[bi,bj]; Sb=S[bi,bj]; e=np.array([[0,1.],[0,1.],[1.,0],[1.,0]]); U,V=np.concatenate([a,c,a,b]),np.concatenate([b,d,c,d]); ww=np.tile(wt,4); T=np.stack([Sb[...,1],Sb[...,1],Sb[...,0],Sb[...,0]],0)*h*B     # target of the four edges before the turn
    use=np.unique(np.concatenate([U,V])); m=np.full(I.size,-1); m[use]=np.arange(len(use)); U,V=m[U],m[V]; n=len(use); X=np.stack([use//(wb+1),use%(wb+1)],1)*float(h*B); X0=X.copy(); Lp=coo_matrix((np.r_[ww,ww,-ww,-ww],(np.r_[U,V,U,V],np.r_[U,V,V,U])),(n,n)).tocsc(); Lp.setdiag(Lp.diagonal()+1e-7); lu=splu(Lp,permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True),diag_pivot_thresh=0.); N=len(bi); T4=T.reshape(4*N,2); its=0
    def turn(X):
        E=(X[V]-X[U]).reshape(4,N,2); M=np.einsum('kni,knj->nij',E,T); al=np.arctan2(M[:,1,0]-M[:,0,1],M[:,0,0]+M[:,1,1]); return np.cos(al),np.sin(al)
    def solve(X):
        cs,sn=turn(X); G=np.stack([cs*T[...,0]-sn*T[...,1],sn*T[...,0]+cs*T[...,1]],-1).reshape(4*N,2)*ww[:,None]; r=np.zeros((n,2)); np.add.at(r,V,G); np.add.at(r,U,-G); return lu.solve(r+1e-7*X)
    F=[];Q=[]                                                               # the last few steps, to go faster (Anderson)
    for its in range(1,rounds+1):
        Y=solve(X); f=Y-X; step=float(np.abs(f-f.mean(0)).max()); F.append(f.ravel()); Q.append(Y.ravel()); F,Q=F[-6:],Q[-6:]
        if step<tol: X=Y; break
        if len(F)>1:
            dF=np.stack([F[i+1]-F[i] for i in range(len(F)-1)],1); dQ=np.stack([Q[i+1]-Q[i] for i in range(len(Q)-1)],1); g=np.linalg.lstsq(dF.T@dF+1e-10*np.trace(dF.T@dF)*np.eye(dF.shape[1]),dF.T@F[-1],rcond=None)[0]; X=(Q[-1]-dQ@g).reshape(-1,2) if np.abs(g).max()<20 else Y
        else: X=Y
    # every part that hangs together keeps the turn and the place it had
    lab,nl=ndi.label(act,np.ones((3,3))); nd=np.zeros(n); part=np.zeros(n,int); part[m[a]]=part[m[b]]=part[m[c]]=part[m[d]]=lab[bi,bj]; np.add.at(nd,m[a],wt); np.add.at(nd,m[d],wt)
    for q in range(1,nl+1):
        z=part==q; ww_=nd[z]+1e-9; ma=(X[z]*ww_[:,None]).sum(0)/ww_.sum(); mb=(X0[z]*ww_[:,None]).sum(0)/ww_.sum(); K=((X[z]-ma)*ww_[:,None]).T@(X0[z]-mb); al=np.arctan2(K[0,1]-K[1,0],K[0,0]+K[1,1]); R=np.array([[np.cos(al),-np.sin(al)],[np.sin(al),np.cos(al)]]); X[z]=(X[z]-ma)@R.T+mb
    Y=np.full((hb+1,wb+1,2),np.nan); Y.reshape(-1,2)[use]=X; cs,sn=turn(X); E=(X[V]-X[U]).reshape(4,N,2)/(h*B); J=np.stack([(E[2]+E[3])/2,(E[0]+E[1])/2],-1); Si=np.linalg.inv(Sb); r1,r2=stretch((J@Si)[...,0],(J@Si)[...,1]); g=full[bi,bj]; return Y,its,(r1[g],r2[g],wt[g])
@nb.njit(cache=True)
def raster(Y,use,y0,x0,h,Hn,Wn):
    "the new page's grid points (every h pixels from y0, x0): where on the old page (cells) each comes from. use: quads with papyrus at all four corners"
    O=np.full((Hn,Wn,2),np.nan,np.float32); H,W=use.shape
    for r in range(H):
        for c in range(W):
            if not use[r,c]: continue
            for t in range(2):
                if t==0: ar,ac,br,bc,cr,cc=r,c,r,c+1,r+1,c
                else: ar,ac,br,bc,cr,cc=r+1,c+1,r+1,c,r,c+1
                ay,ax=(Y[ar,ac,0]-y0)/h,(Y[ar,ac,1]-x0)/h; by,bx=(Y[br,bc,0]-y0)/h,(Y[br,bc,1]-x0)/h; cy,cx=(Y[cr,cc,0]-y0)/h,(Y[cr,cc,1]-x0)/h; dt=(by-ay)*(cx-ax)-(bx-ax)*(cy-ay)
                if not abs(dt)>1e-9: continue
                for i in range(max(0,int(np.ceil(min(ay,by,cy)-1e-6))),min(Hn-1,int(np.floor(max(ay,by,cy)+1e-6)))+1):
                    for j in range(max(0,int(np.ceil(min(ax,bx,cx)-1e-6))),min(Wn-1,int(np.floor(max(ax,bx,cx)+1e-6)))+1):
                        u=((i-ay)*(cx-ax)-(j-ax)*(cy-ay))/dt; v=((by-ay)*(j-ax)-(bx-ax)*(i-ay))/dt
                        if u>=-1e-6 and v>=-1e-6 and u+v<=1+1e-6: O[i,j,0]=ar+u*(br-ar)+v*(cr-ar); O[i,j,1]=ac+u*(bc-ac)+v*(cc-ac)
    return O
def bil(Z,rc):
    h,w=Z.shape[:2]; i=np.clip(np.floor(rc).astype(int),0,[h-2,w-2]); f=(rc-i)[...,None]; y,x=i[...,0],i[...,1]; a,b=f[...,0,:],f[...,1,:]; return (1-a)*(1-b)*Z[y,x]+(1-a)*b*Z[y,x+1]+a*(1-b)*Z[y+1,x]+a*b*Z[y+1,x+1]
def flatten(V,step):
    """V: positions on the old page, a point every `step` map pixels. Returns the positions on the new page, the places on the old map (map pixels, row and column) and what was found"""
    st=4.*step; P=V.astype('f8'); ok=np.isfinite(P).all(-1); H,W=ok.shape; n0=int(ok.sum())
    if n0<60 or min(H,W)<6: return None
    dy=np.nan_to_num(np.linalg.norm(P[1:]-P[:-1],axis=-1)); dx=np.nan_to_num(np.linalg.norm(P[:,1:]-P[:,:-1],axis=-1)); wide=np.zeros((H,W),bool); wide[1:-1]|=(dy[1:]>LOSS*st)&(dy[:-1]>LOSS*st); wide[:,1:-1]|=(dx[:,1:]>LOSS*st)&(dx[:,:-1]>LOSS*st); wide&=ok; by=dy>JUMP*st; bx=dx>JUMP*st; edge=np.zeros((H,W),bool); edge[1:]|=by; edge[:-1]|=by; edge[:,1:]|=bx; edge[:,:-1]|=bx; keep=ok&~wide; deep=ndi.distance_transform_edt(np.pad(keep&~edge,1))[1:-1,1:-1]; dup=twice(P,keep,deep); keep&=~dup
    lab,n=ndi.label(keep); s=np.bincount(lab.ravel(),minlength=n+1); s[0]=0; keep&=s[lab]>=40
    if keep.sum()<60: return None
    Y,its,(r1,r2,w)=layout(np.where((keep|(ok&~dup))[...,None],P,np.nan),keep|(ok&~dup),st,step); hb,wb=Y.shape[0]-1,Y.shape[1]-1; r,c=np.meshgrid(np.arange(H)/B,np.arange(W)/B,indexing='ij'); Yf=bil(np.where(np.isfinite(Y),Y,0.),np.stack([r,c],-1)); q=keep[:-1,:-1]&keep[1:,:-1]&keep[:-1,1:]&keep[1:,1:]&~by[:,:-1]&~by[:,1:]&~bx[:-1]&~bx[1:]; far=lambda a:np.linalg.norm(a,axis=-1)>8*step; e1=far(Yf[1:]-Yf[:-1]); e2=far(Yf[:,1:]-Yf[:,:-1]); q&=~(e1[:,:-1]|e1[:,1:]|e2[:-1]|e2[1:]); m=np.isfinite(Yf).all(-1)&keep; y0,x0=np.floor(Yf[m].min(0)/step)*step; y1,x1=Yf[m].max(0); Hn,Wn=int((y1-y0)//step)+2,int((x1-x0)//step)+2
    if Hn*Wn>6e7: return None
    O=raster(Yf,q,y0,x0,float(step),Hn,Wn); g=np.isfinite(O[...,0]); N=np.full((Hn,Wn,3),np.nan,'f4')
    if g.sum()<60: return None
    N[g]=bil(P,O[g].astype('f8')); return N,O*np.float32(step),dict(cells=n0,kept=int(keep.sum()),squashed=int(wide.sum()),twice=int(dup.sum()),jumps=int(by.sum()+bx.sum()),rounds=its,within10=round(float(w[(r1<1.1)&(r2>.9)].sum()/max(w.sum(),1e-9)),3),within5=round(float(w[(r1<1.05)&(r2>.95)].sum()/max(w.sum(),1e-9)),3),size=(Hn,Wn),was=(H,W))
