"""Independent implementations of published scaling-law forms for this audit."""
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
from scipy.stats import qmc

def predict(kind,theta,n):
 n=np.asarray(n,dtype=float);p=np.asarray(theta,dtype=float)
 if kind=='bayesian':
  low=expit(p[0]);high=low+(1-low)*expit(p[1]);return low+(high-low)*expit(p[2]+np.exp(p[3])*n)
 C,alpha,K=np.exp(p[:3]);positive=np.maximum(n,1)
 if kind=='power':nll=C*positive**(-alpha)+K
 elif kind=='bounded':nll=C*np.exp(-alpha*np.log1p(positive/np.exp(p[3])))+K
 elif kind=='logistic':nll=K+C*expit(-alpha*(np.log(positive)-p[3]))
 else:raise ValueError(kind)
 return np.exp(-nll)

def fit_all(kind,n,y):
 dim=3 if kind=='power' else 4;starts=8*qmc.Sobol(dim,scramble=False).random_base2(4)-4;results=[]
 for i,p in enumerate(starts):
  fit=least_squares(lambda t:predict(kind,t,n)-y,p,bounds=(-12,8),max_nfev=1000,ftol=1e-10,xtol=1e-10,gtol=1e-10)
  full=predict(kind,fit.x,np.arange(48));assert np.isfinite(full).all()
  results.append(dict(start=i,theta=fit.x.tolist(),success=bool(fit.success),status=int(fit.status),nfev=int(fit.nfev),sse=float(np.sum((predict(kind,fit.x,n)-y)**2)),predictions=full.tolist()))
 return results
