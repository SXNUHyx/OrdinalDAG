"""Numerical core: correlation regularisation, acyclicity, Gaussian DAG fit,
greedy BIC search for the M-step, and the OCE of a latent interval intervention
(Proposition 4)."""
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.integrate import quad
from scipy.stats import norm,truncnorm


def regularize(S):
    v,U=np.linalg.eigh((S+S.T)/2);S=(U*np.maximum(v,1e-5))@U.T
    d=np.sqrt(np.diag(S));return S/d[:,None]/d[None,:]


def acyclic(A):
    left=np.sum(A,axis=0).copy();seen=0;todo=list(np.where(left==0)[0])
    while todo:
        i=todo.pop();seen+=1
        for j in np.where(A[i])[0]:
            left[j]-=1
            if left[j]==0:todo.append(j)
    return seen==len(A)


def fit_gaussian(S,A):
    # A[source,target]; B[target,source]
    d=len(S);B=np.zeros((d,d));v=np.diag(S).copy()
    for j in range(d):
        pa=np.flatnonzero(A[:,j])
        if len(pa):
            b=np.linalg.solve(S[np.ix_(pa,pa)],S[pa,j]);B[j,pa]=b;v[j]=max(1e-6,S[j,j]-S[j,pa]@b)
    W=np.linalg.inv(np.eye(d)-B);Cov=W@np.diag(v)@W.T
    scale=np.sqrt(np.diag(Cov));B=B*scale[None,:]/scale[:,None];v=v/scale**2
    return B,v,regularize(Cov)


def search(S,N,lam,allowed,start=None,max_moves=500):
    d=len(S);A=np.zeros((d,d),bool) if start is None else start.copy();cache={}
    def local(j,parentmask):
        key=(j,parentmask.tobytes())
        if key not in cache:
            pa=np.flatnonzero(parentmask)
            r=S[j,j]
            if len(pa):r-=S[j,pa]@np.linalg.solve(S[np.ix_(pa,pa)],S[pa,j])
            cache[key]=-N*.5*np.log(max(r,1e-8))-lam*.5*np.log(max(N,2))*len(pa)
        return cache[key]
    def total(a):return sum(local(j,a[:,j]) for j in range(d))
    score=total(A)
    for move in range(max_moves):
        best=score;winner=None
        for i in range(d):
          for j in range(d):
            if i==j:continue
            if A[i,j]:
                c=A.copy();c[i,j]=False;s=total(c)
                if s>best+1e-8:best=s;winner=c.copy()
                if allowed[j,i] and not A[j,i]:
                    c[j,i]=True
                    if acyclic(c):
                        s=total(c)
                        if s>best+1e-8:best=s;winner=c.copy()
            elif allowed[i,j] and not A[j,i]:
                c=A.copy();c[i,j]=True
                if acyclic(c):
                    s=total(c)
                    if s>best+1e-8:best=s;winner=c.copy()
        if winner is None:return A,score,True
        A=winner;score=best
    return A,score,False


def oce(B,v,cuts,source,target,low=0,high=None):
    """Same latent stochastic interval intervention as original DIS integral.
    Draw latent source from its fitted marginal Gaussian truncated to the category;
    remove its incoming arrows, propagate through the fitted DAG.
    """
    if source==target:raise ValueError('Choose distinct source and target')
    if high is None:high=len(cuts[source])-2
    d=len(B);W=np.linalg.inv(np.eye(d)-B);S=W@np.diag(v)@W.T;sd_i=np.sqrt(S[source,source])
    b=B.copy();b[source]=0;wd=np.linalg.inv(np.eye(d)-b);vv=np.array(v,copy=True);vv[source]=0
    variance=float((wd@np.diag(vv)@wd.T)[target,target]);coef=wd[target,source]
    if abs(coef)<1e-12:return np.zeros(len(cuts[target])-1)
    sd=np.sqrt(max(variance,1e-12));out=[]
    for level in [low,high]:
        lo,hi=cuts[source][level:level+2];mass=ndtr(hi/sd_i)-ndtr(lo/sd_i)
        if mass<1e-10:raise ValueError('Intervention category has negligible probability')
        probs=[]
        for a,bnd in zip(cuts[target][:-1],cuts[target][1:]):
            f=lambda y:(ndtr((bnd-coef*y)/sd)-ndtr((a-coef*y)/sd))*(np.exp(-.5*(y/sd_i)**2)/(sd_i*np.sqrt(2*np.pi)))/mass
            probs.append(quad(f,lo,hi,epsabs=1e-7)[0])
        out.append(probs)
    return np.asarray(out[1])-np.asarray(out[0])


def ancestors(A,source,target):
    seen={source};todo=[source]
    while todo:
        i=todo.pop()
        for j in np.flatnonzero(A[i]):
            if j==target:return True
            if j not in seen:seen.add(j);todo.append(j)
    return False
