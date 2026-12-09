"""V5A: overdamped compliant mechanics and frictionless unilateral walls.
No external physics backend. Contact QP is a mechanical force balance, not a controller.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize, nnls
from shapely.geometry import LineString
from shapely.prepared import prep
from shapely.ops import unary_union
from locomotion_v1 import L, BODY_RADIUS, rot, geometry


def stage_entrance(maze, n_joints):
    """Extend the east-facing entrance backwards, without adding a graph edge."""
    half=(n_joints+1)*L/2
    start=maze.xy[maze.start]
    maze.staging_length=0.
    maze.staging_segment=None
    if half+BODY_RADIUS+.04 > maze.junction_radius:
        maze.staging_length=half+.10
        end=start-np.array([maze.staging_length,0.])
        maze.staging_segment=[end.tolist(),start.tolist()]
        maze.free=unary_union([maze.free,LineString([end,start]).buffer(maze.corridor_radius)])
        maze.boundary=maze.free.boundary
    return maze


def resistance(q):
    """Full RFT matrix, including joint and rotational drag terms."""
    n=len(q); nl=n+1
    p,_,u,normal,r,_,verts=geometry(q,np.zeros(n))
    A=(np.arange(nl)[:,None]>np.arange(n)[None,:]).astype(float)
    A-=A.mean(axis=0)
    dv=np.concatenate([np.zeros((1,2,n)), -L*np.cumsum(normal[:,:,None]*A[:,None,:],axis=0)])
    dr=(dv[:-1]+dv[1:])/2
    dv-=dr.mean(axis=0); dr=(dv[:-1]+dv[1:])/2
    J=np.zeros((nl,2,n+3)); J[:,:,:2]=np.eye(2); J[:,:,2]=np.stack([-r[:,1],r[:,0]],axis=1); J[:,:,3:]=dr
    C=L*(u[:,:,None]*u[:,None,:]+8*normal[:,:,None]*normal[:,None,:])
    angular=np.column_stack([np.zeros((nl,2)),np.ones(nl),A])
    R=np.einsum('nai,nab,nbj->ij',J,C,J)+8*L**3/12*(angular.T@angular)
    V=np.zeros((nl+1,2,n+3)); V[:,:,:2]=np.eye(2); V[:,:,2]=np.stack([-verts[:,1],verts[:,0]],axis=1); V[:,:,3:]=dv
    return R,verts,V


def project_velocity(R, f, J, lower):
    """Solve min .5 v'Rv-f'v, Jv>=lower. Return velocity and reactions.
    Whitened primal SLSQP, with NNLS recovery of nonnegative KKT multipliers.
    """
    free=np.linalg.solve(R,f)
    if len(J)==0 or np.min(J@free-lower)>=-1e-10:
        return free,np.zeros(len(J))
    Lc=np.linalg.cholesky(R)
    T=solve_triangular(Lc.T,np.eye(len(f)),lower=False)
    A=J@T; rhs=lower-J@free
    # Fast active-set path; fall back to convex primal solver on degeneracy.
    active=[]; w=np.zeros(len(f)); lam=np.zeros(len(J)); ok=False
    for _ in range(2*len(f)+12):
        slack=A@w-rhs
        if np.min(slack)>=-1e-9:
            ok=True; break
        k=int(np.argmin(slack))
        if k in active: break
        active.append(k)
        while active:
            B=A[active]; multip=np.linalg.lstsq(B@B.T,rhs[active],rcond=1e-11)[0]
            if np.min(multip)>=-1e-9:
                w=B.T@multip; break
            active.pop(int(np.argmin(multip)))
        if not active: w=np.zeros(len(f))
    if ok:
        if active: lam[active]=np.maximum(multip,0.)
        if np.linalg.norm(A.T@lam-w)<1e-7 and np.max(np.abs(lam*(A@w-rhs)))<1e-7: return free+T@w,lam
    res=minimize(lambda x:.5*x@x,w,jac=lambda x:x,method='SLSQP',constraints=[dict(type='ineq',fun=lambda x:A@x-rhs,jac=lambda x:A)],options=dict(ftol=1e-11,maxiter=100))
    if np.min(A@res.x-rhs)<-1e-7: raise RuntimeError('Contact QP infeasible or failed')
    idx=np.where(np.abs(A@res.x-rhs)<2e-6)[0]
    if len(idx): lam[idx]=nnls(A[idx].T,res.x,maxiter=1000)[0]
    if np.linalg.norm(A.T@lam-res.x)>2e-5*(1+np.linalg.norm(res.x)): raise RuntimeError('Contact QP KKT residual too large')
    return free+T@res.x,lam


class ContactMechanics:
    def __init__(self,maze,n,stiffness=35.,damping=.08):
        self.maze=maze;self.n=n;self.k=stiffness;self.c=damping
        self.safe=prep(maze.free); self.eroded=prep(maze.free.buffer(-BODY_RADIUS))
        boundary=maze.boundary
        rings=[boundary] if boundary.geom_type=='LineString' else list(boundary.geoms)
        segments=np.concatenate([np.stack([np.asarray(r.coords)[:-1],np.asarray(r.coords)[1:]],axis=1) for r in rings])
        self.a=segments[:,0]; self.b=segments[:,1]; self.d=self.b-self.a; self.dd=np.sum(self.d**2,axis=1)
        good=self.dd>1e-20; self.a=self.a[good];self.b=self.b[good];self.d=self.d[good];self.dd=self.dd[good]
        self.lo=np.minimum(self.a,self.b);self.hi=np.maximum(self.a,self.b)
        self.forces=[];self.peak_force=0.;self.max_penetration=0.;self.substeps=0;self.contact_substeps=0;self.rejected=0;self.min_clearance=np.inf
        self.margin=.001; self.contact_range=.035
    def world(self,z,q):return geometry(q,np.zeros(self.n))[-1]@rot(z[2]).T+z[:2]
    def valid(self,verts):
        line=LineString(verts)
        return self.eroded.covers(line) and line.distance(self.maze.boundary)>=BODY_RADIUS-1e-9
    def candidates(self,world,Vworld,reach):
        """Closest feature pairs of every nearby wall segment and each body link.
        For disjoint segments, the nearest pair includes at least one endpoint.
        Include all nearby endpoint projections, not just one per link.
        """
        pad=BODY_RADIUS+reach
        mask=np.all(self.hi>=world.min(0)-pad,axis=1)&np.all(self.lo<=world.max(0)+pad,axis=1)
        a,b,d,dd=self.a[mask],self.b[mask],self.d[mask],self.dd[mask]
        rows=[];gaps=[];points=[];normals=[];links=[]
        for i,(p,end) in enumerate(zip(world[:-1],world[1:])):
            e=end-p
            local=np.all(np.maximum(a,b)>=np.minimum(p,end)-pad,axis=1)&np.all(np.minimum(a,b)<=np.maximum(p,end)+pad,axis=1)
            if not np.any(local):continue
            aa,bb,ddir,ds=a[local],b[local],d[local],dd[local]
            pairs=[]
            for wp in (aa,bb):
                t=np.clip((wp-p)@e/(e@e),0,1);pairs.append((t,p+t[:,None]*e,wp))
            for t,cp in ((0.,p),(1.,end)):
                u=np.clip(np.sum((cp-aa)*ddir,axis=1)/ds,0,1);pairs.append((np.full(len(aa),t),np.broadcast_to(cp,aa.shape),aa+u[:,None]*ddir))
            for t,cp,wp in pairs:
                delta=cp-wp;dist=np.linalg.norm(delta,axis=1);sel=(dist<BODY_RADIUS+reach)&(dist>1e-10)
                for tt,pp,nn,di in zip(t[sel],cp[sel],delta[sel]/dist[sel,None],dist[sel]):
                    row=nn@((1-tt)*Vworld[i]+tt*Vworld[i+1]);rows.append(row);gaps.append(di-BODY_RADIUS);points.append(pp-BODY_RADIUS*nn);normals.append(nn);links.append(i)
        if not rows:return np.empty((0,self.n+3)),np.empty(0),[],[],[]
        # Duplicate feature pairs at polygon vertices / link endpoints are common.
        rows=np.array(rows);gaps=np.array(gaps)
        _,idx=np.unique(np.round(np.column_stack([rows,gaps]),8),axis=0,return_index=True)
        return rows[idx],gaps[idx],np.array(points)[idx],np.array(normals)[idx],np.array(links)[idx]
    def step(self,z,q,target,dt):
        remaining=dt;h=dt;aggregate=[];peak=0.
        while remaining>1e-10:
            h=min(h,remaining);R,verts,V=resistance(q);R[3:,3:]+=np.eye(self.n)*(self.c+h*self.k)
            f=np.r_[np.zeros(3),self.k*(target-q)]
            free=np.linalg.solve(R,f);rotation=rot(z[2]);world=verts@rotation.T+z[:2];Vworld=rotation@V
            reach=self.contact_range+h*np.max(np.linalg.norm(Vworld@free,axis=1))
            clearance=LineString(world).distance(self.maze.boundary)-BODY_RADIUS
            if clearance<reach:
                J,gaps,points,normals,links=self.candidates(world,Vworld,reach)
            else:J=np.empty((0,self.n+3));gaps=np.empty(0);points=normals=links=[]
            try:
                velocity,lam=project_velocity(R,f,J,(self.margin-gaps)/h)
                zz=z.copy();zz[:2]+=h*(rot(z[2]+h*velocity[2]/2)@velocity[:2]);zz[2]+=h*velocity[2];qq=q+h*velocity[3:]
                valid=self.valid(self.world(zz,qq))
            except (RuntimeError, ValueError, np.linalg.LinAlgError):valid=False
            if not valid:
                self.rejected+=1;h/=2
                if h<dt/1024:raise RuntimeError('Contact integrator could not find a nonpenetrating step; reduce mechanical step or inspect geometry.')
                continue
            z,q=zz,qq;remaining-=h;self.substeps+=1
            self.min_clearance=min(self.min_clearance,LineString(self.world(z,q)).distance(self.maze.boundary)-BODY_RADIUS)
            current=[]
            if len(lam) and np.max(lam)>1e-6:
                self.contact_substeps+=1
                for i in np.unique(links[lam>1e-6]):
                    ids=np.flatnonzero((links==i)&(lam>1e-6));weights=lam[ids];force=(weights[:,None]*normals[ids]).sum(0);point=np.average(points[ids],axis=0,weights=weights)
                    current.append(dict(link=int(i),point=point.tolist(),force=force.tolist(),load=float(weights.sum())))
                peak=max(peak,sum(v['load'] for v in current));self.peak_force=max(self.peak_force,peak)
                aggregate=current
            h=min(2*h,remaining)
        self.forces=aggregate
        return z,q
