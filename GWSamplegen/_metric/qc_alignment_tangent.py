"""v0.3.6 QC alignment JVPs. No finite differences in this implementation.

Array sensitivities have shape primal.shape + (n_parameters,). They are TOTAL
sensitivities at moving sample times; the time-column sensitivity is required.
Exact mode differentiates fixed discrete choices. Continuous mode replaces
sampled crossings by spline roots. Event mode preserves the production primal
and differentiates the underlying transverse root; diagnostics distinguish it.
"""
import ast
from functools import cache
from . import source_digest
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import splu


@cache
def verify_source(root):
    manifest = json.loads(Path(__file__).with_name('source_manifest.json').read_text())
    for name, expected in manifest.items():
        actual = source_digest(Path(root)/name)
        if actual != expected:
            raise ValueError('Source hash mismatch: ' + name)
    return manifest


class Scalar:
    """Small real forward-mode scalar, including variable exponents."""
    __array_priority__ = 1000
    def __init__(self, v, d):
        self.v, self.d = float(v), np.asarray(d, float)
    def pair(self, b):
        return b if isinstance(b, Scalar) else Scalar(b, np.zeros_like(self.d))
    def __add__(self,b):
        b=self.pair(b); return Scalar(self.v+b.v,self.d+b.d)
    __radd__=__add__
    def __neg__(self): return Scalar(-self.v,-self.d)
    def __sub__(self,b): return self+-self.pair(b)
    def __rsub__(self,b): return self.pair(b)+-self
    def __mul__(self,b):
        b=self.pair(b); return Scalar(self.v*b.v,self.d*b.v+self.v*b.d)
    __rmul__=__mul__
    def __truediv__(self,b):
        b=self.pair(b); return Scalar(self.v/b.v,(self.d-self.v/b.v*b.d)/b.v)
    def __rtruediv__(self,b): return self.pair(b)/self
    def __pow__(self,b):
        if isinstance(b,Scalar):
            if self.v<=0: raise ValueError('Variable power requires positive base')
            v=self.v**b.v
            return Scalar(v,v*(b.d*np.log(self.v)+b.v*self.d/self.v))
        if b==0: return self.pair(1)
        return Scalar(self.v**b,b*self.v**(b-1)*self.d)
    def __abs__(self):
        if self.v==0: raise ValueError('Absolute-value boundary')
        return self if self.v>0 else -self
    def __lt__(self,b): return self.v<self.pair(b).v
    def __le__(self,b): return self.v<=self.pair(b).v
    def __gt__(self,b): return self.v>self.pair(b).v
    def __ge__(self,b): return self.v>=self.pair(b).v


def isco_radius(a):
    # Implicit Kerr ISCO relation avoids cancellation and sign/sqrt at a=0.
    v=a.v if isinstance(a,Scalar) else float(a)
    if abs(v)>=1: raise ValueError('Extremal/out-of-range Kerr spin')
    z1=1+(1-v*v)**(1/3)*((1+v)**(1/3)+(1-v)**(1/3))
    z2=np.sqrt(3*v*v+z1*z1)
    r=3+z2-np.sign(v)*np.sqrt(max(0,(3-z1)*(3+z1+2*z2)))
    if not isinstance(a,Scalar): return r
    slope=-(8*np.sqrt(r)-6*v)/(2*r-6+4*v/np.sqrt(r))
    return Scalar(r,slope*a.d)


def load_functions(root, relative, names, env):
    tree=ast.parse((Path(root)/relative).read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names): raise ValueError('Missing pinned functions')
    for node in nodes:
        node.decorator_list=[]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),relative,'exec'),env)
    return env


class AlignmentFits:
    """Inputs [lnq, chi1, chi2]; outputs [r_ISCO, NR_deltaT, remnant_spin]."""
    def __init__(self,root):
        verify_source(root)
        env={'np':np,'calc_isco_radius':isco_radius,
             '_bbh_HBR2016_setup':lambda m1,m2,c1,c2:(m1,m2,c1,c2,m2/m1)}
        load_functions(root,'pyseobnr/eob/utils/nr_utils.py',
            ['_bbh_HBR2016_ell','bbh_final_spin_non_precessing_HBR2016'],env)
        load_functions(root,'pyseobnr/eob/fits/fits_Hamiltonian.py',
            ['NR_deltaT','NR_deltaT_NS'],env)
        self.env=env
    def evaluate(self,point,q_value=None):
        lq,c1,c2=[Scalar(v,np.eye(3)[i]) for i,v in enumerate(point)]
        q=Scalar(np.exp(lq.v) if q_value is None else q_value,np.exp(lq.v)*lq.d)
        m1=q/(1+q); m2=1/(1+q); nu=m1*m2
        a=self.env['bbh_final_spin_non_precessing_HBR2016'](m1,m2,c1,c2,version='M3J4')
        dt=self.env['NR_deltaT_NS'](nu)+self.env['NR_deltaT'](nu,m1*c1+m2*c2,m1*c1-m2*c2)
        from pyseobnr.eob.dynamics.postadiabatic_C import Kerr_ISCO
        from pyseobnr.eob.fits.fits_Hamiltonian import NR_deltaT, NR_deltaT_NS
        r=isco_radius(a)
        # Match the production fit and Kerr kernels, including roundoff.
        r.v=Kerr_ISCO(c1.v,c2.v,m1.v,m2.v)[0]
        native_nu=q.v/(1+q.v)**2
        dt.v=NR_deltaT_NS(native_nu)+NR_deltaT(native_nu,m1.v*c1.v+m2.v*c2.v,m1.v*c1.v-m2.v*c2.v)
        out=[r,dt,a]
        return np.array([s.v for s in out]),np.array([s.d for s in out])


def background_start(duration,nu,duration_d,nu_d,mtsun=4.9254909476412675e-6,retries=0):
    """Exact duration/PN/clamp/retry algebra, conditioned on retry count.

    QC integrations decide retries externally. Return omega, JVP, branch record.
    The lower bound uses the production lal.MTSUN_SI when supplied by caller.
    """
    T=Scalar(duration,duration_d); n=Scalar(nu,nu_d)
    upper=1 / 10**1.5; lower=10*np.pi*5*mtsun
    branches=[]
    if duration<=250:
        buffer=1.; omega=T.pair(upper); branches.append('short')
    else:
        buffer=.9; tau=n/5.0*T
        pn=1+(743/4032+n*11/48)*tau**(-1/4)-np.pi/5*tau**(-3/8)+(19583/254016+n*24401/193536+n*n*31/288)*tau**(-1/2)+(-11891/53760+n*109/1920)*np.pi*tau**(-5/8)
        if pn.v<=0:
            pn=1+(743/4032+n*11/48)*tau**(-1/4); branches.append('PN_fallback')
        omega=buffer*(tau**(-1/4)/4*pn)**1.5
        if omega.v>upper: omega=T.pair(upper); buffer=1.; branches.append('upper')
        elif omega.v<lower: omega=T.pair(lower); buffer=1.; branches.append('lower')
        else: branches.append('PN')
    if not isinstance(retries,int) or retries<0: raise ValueError('Invalid retry count')
    for _ in range(retries):
        buffer-=.1
        if buffer<.1: raise ValueError('Production exhausted retry buffer')
        omega=buffer*omega
    return omega.v,omega.d,{'branches':branches,'retries':retries,'buffer':buffer}


class MovingSpline:
    """Cubic spline and analytic JVP in ordinates AND abscissae.

    Uses a sparse second-derivative system; O(n) storage and factorization.
    Four or more knots required. Matches SciPy not-a-knot / GSL natural.
    """
    def __init__(self,x,y,dx,dy,bc='not-a-knot'):
        self.x=np.asarray(x,float); self.dx=np.asarray(dx,float)
        y=np.asarray(y,float); dy=np.asarray(dy,float)
        if y.ndim==1: y=y[:,None]; dy=dy[:,None,:]
        n=len(x); p=self.dx.shape[1]
        if n<4 or y.shape[0]!=n or dy.shape!=y.shape+(p,) or self.dx.shape!=(n,p):
            raise ValueError('Invalid spline/JVP shapes; require >=4 knots')
        if np.any(np.diff(x)<=0) or not all(np.isfinite(v).all() for v in (x,y,dx,dy)):
            raise ValueError('Non-finite data or non-increasing times')
        if bc not in ('natural','not-a-knot'): raise ValueError('Unsupported boundary')
        self.spline=CubicSpline(x,y,bc_type=bc)
        h=np.diff(x); dh=np.diff(dx,axis=0); m=self.spline(x,2)
        sec=np.diff(y,axis=0)/h[:,None]
        ds=(np.diff(dy,axis=0)-sec[:,:,None]*dh[:,None,:])/h[:,None,None]
        A=lil_matrix((n,n)); rhs=np.zeros((n,y.shape[1],p))
        for i in range(1,n-1):
            A[i,i-1:i+2]=[h[i-1],2*(h[i-1]+h[i]),h[i]]
            rhs[i]=6*(ds[i]-ds[i-1])-(m[i-1]+2*m[i])[:,None]*dh[i-1]-(2*m[i]+m[i+1])[:,None]*dh[i]
        if bc=='natural': A[0,0]=1; A[-1,-1]=1
        else:
            A[0,:3]=[-h[1],h[0]+h[1],-h[0]]
            rhs[0]=(m[0]-m[1])[:,None]*dh[1]+(m[2]-m[1])[:,None]*dh[0]
            A[-1,-3:]=[-h[-1],h[-2]+h[-1],-h[-2]]
            rhs[-1]=(m[-3]-m[-2])[:,None]*dh[-1]+(m[-1]-m[-2])[:,None]*dh[-2]
        dm=splu(A.tocsc()).solve(rhs.reshape(n,-1)).reshape(rhs.shape)
        c3=np.diff(m,axis=0)/(6*h[:,None]); dc3=(np.diff(dm,axis=0)-6*c3[:,:,None]*dh[:,None,:])/(6*h[:,None,None])
        c2=m[:-1]/2; dc2=dm[:-1]/2
        c1=sec-h[:,None]*(2*m[:-1]+m[1:])/6
        dc1=ds-dh[:,None,:]*(2*m[:-1]+m[1:])[:,:,None]/6-h[:,None,None]*(2*dm[:-1]+dm[1:])/6
        self.c=np.array([y[:-1],c1,c2,c3]); self.dc=np.array([dy[:-1],dc1,dc2,dc3])
    def evaluate(self,q,dq):
        q=np.atleast_1d(q); dq=np.asarray(dq,float).reshape(len(q),-1)
        i=np.clip(np.searchsorted(self.x,q,side='right')-1,0,len(self.x)-2)
        u=q-self.x[i]; du=dq-self.dx[i]
        c=self.c[:,i]; dc=self.dc[:,i]
        val=self.spline(q)
        der=sum(dc[k]*u[:,None,None]**k for k in range(4))
        slope=sum(k*c[k]*u[:,None]**(k-1) for k in range(1,4))
        return val,der+slope[:,:,None]*du[:,None,:]


def crossing(data,tangent,target,target_d,mode,record,label,half=False,derivative_target=None,physical=False):
    """Reproduce production zoom search, optionally use its nearby smooth root.

    physical=True means the caller replaces dt with a crossing on the native
    accepted steps, so a missing fine-spline root is not an error. The fine
    arrays omit the terminal raw sample, where that crossing often lies.
    """
    p=tangent.shape[-1]; original=data
    n=len(data)//2
    N=int((data[-1,0]-data[n if half else 0,0])/.001)
    if N<2: raise ValueError('Production zoom grid too short')
    if half and len(data)%2: n+=1
    subsets=[slice(n,None),slice(None,n)] if half else [slice(None)]
    for k,subset in enumerate(subsets):
        a=data[subset]; da=tangent[subset]
        s=MovingSpline(a[:,0],a[:,1],da[:,0],da[:,1],bc='natural')
        zoom=np.linspace(a[0,0],a[-1,0],N)
        rv=s.spline(zoom)[:,0]; idx=int(np.argmin(abs(rv-target)))
        if not half or k==1 or abs(rv[idx]-target)<=1e-3: break
    fraction=idx/(N-1); t=zoom[idx]
    dt=(1-fraction)*da[0,0]+fraction*da[-1,0]
    entry={'N':N,'index':idx,'half':k,'residual':float(rv[idx]-target),'grid_time':float(t)}
    if mode in ('continuous','event'):
        event_target = target if derivative_target is None else derivative_target
        roots=s.spline.solve(event_target,extrapolate=False)[0]
        if len(roots)==0 and physical and mode=='event':
            entry['derivative_convention']='physical crossing on native accepted steps; no fine-spline root'
            record[label]=entry
            return Scalar(t,dt)
        if len(roots)==0: raise ValueError(label+': no bracketed continuous crossing')
        root=float(roots[np.argmin(abs(roots-t))])
        slope=float(s.spline(root,1)[0])
        if abs(slope)<1e-10: raise ValueError(label+': tangential crossing')
        _,partial=s.evaluate([root],np.zeros((1,p)))
        dt=(target_d-partial[0,0])/slope
        entry['continuous_shift']=root-entry['grid_time']
        if derivative_target is not None:
            entry['derivative_target']=float(derivative_target)
        # Production quantizes a transverse crossing on a .001M search grid.
        # The event convention retains that primal and differentiates the
        # underlying crossing. Freezing the integer minimizer loses target
        # motion and leaves spurious adaptive-mesh dependence downstream.
        if mode=='continuous': t=root
        else: entry['derivative_convention']='continuous transverse event; production sampled primal'
    elif mode!='exact': raise ValueError('mode must be exact, continuous or event')
    record[label]=entry
    return Scalar(t,dt)


def align_background(ecc_low,ecc_fine,qc,qc_fine,d_ecc_low,d_ecc_fine,d_qc,d_qc_fine,
                     r_isco,nr_delta_t,d_r_isco,d_nr_delta_t,mode='exact',ecc_endpoint=None,qc_endpoint=None,physical_crossings=None):
    """Steps 4-5 of SEOBNRv5EHM, including all clips and fine-array truncation.

    QC columns MUST be [t,r,phi,pr,pphi,H,omega,omega_circ] (8), eccentric
    columns the production 10-column arrays. Returns values/JVPs and branch log.
    Does not generate trajectories, NQCs, modes, or ringdown.
    """
    L,F,Q,G=map(lambda x:np.asarray(x,float),(ecc_low,ecc_fine,qc,qc_fine))
    dL,dF,dQ,dG=map(lambda x:np.asarray(x,float),(d_ecc_low,d_ecc_fine,d_qc,d_qc_fine))
    p=dQ.shape[-1]
    for a,da in ((L,dL),(F,dF),(Q,dQ),(G,dG)):
        if da.shape!=a.shape+(p,): raise ValueError('Trajectory JVP shape mismatch')
    if Q.shape[1]!=8 or G.shape[1]!=8 or F.shape[1]!=10 or L.shape[1]!=10:
        raise ValueError('Expected 8-column QC and 10-column eccentric dynamics')
    rec={'mode':mode}
    end=Scalar(F[-1,0],dF[-1,0] if ecc_endpoint is None else ecc_endpoint[0]); begin=Scalar(F[0,0],dF[0,0])
    qc_end=Scalar(G[-1,0],dG[-1,0] if qc_endpoint is None else qc_endpoint[0])
    if Q[-1,1]<F[-1,1]:
        te=end; rr=Scalar(F[-1,1],dF[-1,1] if ecc_endpoint is None else ecc_endpoint[1]); rec['ecc_ref']='endpoint'
        reference_target = None if ecc_endpoint is None or len(ecc_endpoint) < 3 else ecc_endpoint[2]
    else:
        rr=Scalar(Q[-1,1],dQ[-1,1] if qc_endpoint is None else qc_endpoint[1]); rec['ecc_ref']='crossing'
        reference_target = None if qc_endpoint is None or len(qc_endpoint) < 3 else qc_endpoint[2]
        te=crossing(F,dF,rr.v,rr.d,mode,rec,'ecc_crossing',half=True,derivative_target=reference_target,physical=physical_crossings is not None)
        if physical_crossings is not None:
            te.d = physical_crossings['ecc'](reference_target, rr.d, te.v)
    if r_isco<G[-1,1]:
        ti=qc_end; rec['isco']='endpoint'
    else:
        ti=crossing(G,dG,r_isco,np.asarray(d_r_isco),mode,rec,'isco_crossing',physical=physical_crossings is not None); rec['isco']='crossing'
        if physical_crossings is not None:
            ti.d = physical_crossings['qc'](r_isco, np.asarray(d_r_isco), ti.v)
    delta=Scalar(nr_delta_t,d_nr_delta_t)
    ta=ti-delta
    rec['qc_attach_clip']=ta.v>G[-1,0]
    if rec['qc_attach_clip']: ta=qc_end
    if G[-1,1]==rr.v:
        tq=qc_end; rec['qc_ref']='endpoint_equality'
    else:
        tq=crossing(G,dG,rr.v,rr.d,mode,rec,'qc_crossing',derivative_target=reference_target,physical=physical_crossings is not None); rec['qc_ref']='crossing'
        if physical_crossings is not None:
            tq.d = physical_crossings['qc'](reference_target, rr.d, tq.v)
    ie=te+(ti-tq); ae=te+(ta-tq)
    rec['ecc_isco_clip']=ie.v>end.v
    if rec['ecc_isco_clip']: ie=end; ae=ie-delta
    rec['ecc_attach_upper']=ae.v>end.v
    if rec['ecc_attach_upper']: ae=end
    rec['ecc_attach_lower']=ae.v<begin.v
    if rec['ecc_attach_lower']: ae=begin
    qtime=Q[:,0]-tq.v; dqtime=dQ[:,0]-tq.d
    ltime=L[:,0]-te.v; dltime=dL[:,0]-te.d
    ftime=F[:,0]-te.v; dftime=dF[:,0]-te.d
    keep=len(F)
    if qtime[-1]<ftime[-1]:
        idx=int(np.argmin(abs(ftime-qtime[-1])))
        if qtime[-1]<ftime[idx]: idx-=1
        keep=idx+1; F=F[:keep]; dF=dF[:keep]; ftime=ftime[:keep]; dftime=dftime[:keep]
    rec['fine_rows_kept']=keep
    # Source deletes [2,4,5,7], leaving [t,r,pr,omega].
    spline=MovingSpline(qtime,Q[:,[1,3,6]],dqtime,dQ[:,[1,3,6]])
    lv,ld=spline.evaluate(ltime,dltime); fv,fd=spline.evaluate(ftime,dftime)
    rec['low_extrapolation']=bool(np.any(ltime<qtime[0]) or np.any(ltime>qtime[-1]))
    rec['fine_extrapolation']=bool(np.any(ftime<qtime[0]) or np.any(ftime>qtime[-1]))
    scalars=[te,rr,tq,ti,ie,ae]
    return {'times':np.array([s.v for s in scalars]),'d_times':np.array([s.d for s in scalars]),
        'time_names':['t_ref_ecc','r_ref','t_ref_qc','t_ISCO_qc','t_ISCO_ecc','t_attach_ecc'],
        'qc_low':np.column_stack((L[:,0],lv)),'d_qc_low':np.concatenate((dL[:,:1],ld),axis=1),
        'qc_fine':np.column_stack((F[:,0],fv)),'d_qc_fine':np.concatenate((dF[:,:1],fd),axis=1),
        'ecc_fine':F,'d_ecc_fine':dF,'branches':rec}


def build_background(duration,nu,d_duration,d_nu,r_isco,nr_delta_t,d_r_isco,provider,
                     mtsun=4.9254909476412675e-6):
    """Differentiate background selection/retry orchestration around a provider.

    provider(omega, d_omega, r_stop, d_r_stop) -> (low, fine, d_low, d_fine).
    Provider must implement production QC PA/ODE dynamics sensitivities, including
    intrinsic-parameter dependence captured in its closure and terminal events.
    No eccentric-flux approximation to the QC provider is used here.
    """
    d_duration=np.asarray(d_duration,float)
    rstop=.98*r_isco if nr_delta_t>0 else -1.
    drstop=.98*np.asarray(d_r_isco) if nr_delta_t>0 else np.zeros_like(d_duration)
    omega,domega,policy=background_start(duration,nu,d_duration,d_nu,mtsun)
    buffer=policy['buffer']; calls=[]
    while True:
        low,fine,dlow,dfine=provider(omega,domega,rstop,drstop)
        data=np.vstack((low,fine)); derivative=np.concatenate((dlow,dfine),axis=0)
        calls.append({'omega':omega,'duration':float(data[-1,0]),'duration_margin':float(data[-1,0]-duration)})
        if data[-1,0]>=duration: exhausted=False; break
        buffer-=.1
        if buffer<.1: exhausted=True; break
        omega=buffer*omega; domega=buffer*domega
    return {'qc':data,'qc_fine':fine,'d_qc':derivative,'d_qc_fine':dfine,
            'omega':omega,'d_omega':domega,'r_stop':rstop,'d_r_stop':drstop,
            'branches':{'initial_policy':policy,'calls':calls,'exhausted':exhausted}}
