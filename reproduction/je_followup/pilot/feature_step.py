"""Grid-free local update in a distributional metric. NumPy float64, no training.
features, tangent: [samples,features], centered internally. The tangent is dy/dh
of the SAME fixed samples, from the two-step sampler, decoder, and feature map.
Reference moments must be calibration moments, kept separate from final scoring.
"""
import numpy as np

def factor(features):
    f=np.asarray(features,dtype=np.float64)
    if f.ndim!=2 or f.shape[0]<2 or f.shape[1]<1 or not np.isfinite(f).all():
        raise ValueError("Expected finite [n>=2,d>=1] features")
    m=f.mean(axis=0)
    return m,(f-m).T/np.sqrt(len(f)-1)

def root(c):
    c=np.asarray(c,dtype=np.float64)
    if c.ndim!=2 or c.shape[0]!=c.shape[1] or not np.isfinite(c).all() or not np.allclose(c,c.T):
        raise ValueError("covariance must be finite and symmetric")
    e,p=np.linalg.eigh((c+c.T)/2)
    if e.min() < -1e-9*max(1,np.max(abs(e))):
        raise ValueError("covariance must be positive semidefinite")
    return (p*np.sqrt(np.maximum(e,0)))@p.T

def distribution_step(f,df,mu,cov,h0=.5,interval=(.05,.95),damping=0.):
    """Minimize a local quadratic upper model. If n<d, drop implicit zero columns
    from U and U', and take the first n columns of an orthogonal completion of Q.
    Bound on actual distance is exact for affine features only (before damping).
    """
    m,u=factor(f)
    dm,du=factor(df)
    b=root(cov)
    mu=np.asarray(mu,dtype=np.float64)
    lo,hi=interval
    if not (0<lo<=h0<=hi<1 and np.isfinite(damping) and damping>=0):
        raise ValueError("Require a positive interior trust interval and nonnegative damping")
    if u.shape!=du.shape or m.shape!=mu.shape or m.size!=len(b) or not np.isfinite(mu).all():
        raise ValueError("Feature and reference dimensions do not match")
    l,s,rt=np.linalg.svd(b.T@u,full_matrices=False)
    q=l@rt
    numer=(m-mu)@dm+np.sum((u-b@q)*du)
    denom=dm@dm+np.sum(du*du)
    fid=(m-mu)@(m-mu)+np.sum(u*u)+np.sum(b*b)-2*s.sum()
    h=float(np.clip(h0-numer/(denom+damping),lo,hi)) if denom+damping>0 else h0
    return dict(h=h,numerator=float(numer),denominator=float(denom),distance_at_h0=float(fid),
        linearized_upper_bound=float(fid+2*numer*(h-h0)+denom*(h-h0)**2))
