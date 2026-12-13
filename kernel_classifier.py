"""NumPy-only Nyström RBF classifier and monotone probability calibration."""
import numpy as np

class NystromRBFClassifier:
    def __init__(self,seed=42,bandwidth_multiplier=.25,alpha=.1,landmarks=512):
        self.seed=seed;self.bandwidth_multiplier=bandwidth_multiplier;self.alpha=alpha;self.landmarks=landmarks
    def kernel(self,X,Z):
        D=np.maximum((X*X).sum(1)[:,None]+(Z*Z).sum(1)[None,:]-2*X@Z.T,0.)
        return np.exp(-self.gamma*D)
    def features(self,X):return self.kernel(X,self.centers)@self.normalization
    def fit(self,X,y):
        rng=np.random.default_rng(self.seed);ids=rng.choice(len(X),min(self.landmarks,len(X)),replace=False);self.centers=X[ids].copy()
        i=rng.integers(0,len(X),2048);j=rng.integers(0,len(X),2048);dist=np.sum((X[i]-X[j])**2,axis=1);positive=dist[dist>0]
        self.gamma=self.bandwidth_multiplier/max(float(np.median(positive)) if len(positive) else 1.,1e-10)
        e,v=np.linalg.eigh(self.kernel(self.centers,self.centers));self.normalization=v/np.sqrt(np.maximum(e,1e-10))
        H=self.features(X);self.meanH=H.mean(0);self.meany=float(y.mean());H-=self.meanH
        self.beta=np.linalg.solve(H.T@H+self.alpha*np.eye(H.shape[1]),H.T@(y-self.meany));return self
    def predict(self,X):
        if len(X)==0:return np.empty(0)
        return np.concatenate([(self.features(X[i:i+4096])-self.meanH)@self.beta+self.meany for i in range(0,len(X),4096)])

class IsotonicCalibrator:
    """Weighted PAVA on tied scores; linear interpolation and endpoint clipping."""
    def fit(self,scores,y):
        scores=np.asarray(scores,float);y=np.asarray(y,float)
        if not np.isfinite(scores).all() or not np.isin(y,[0,1]).all() or len(y)!=len(scores) or not len(y):raise ValueError('Invalid calibration data')
        self.x,inv,count=np.unique(scores,return_inverse=True,return_counts=True)
        sums=np.bincount(inv,weights=y);blocks=[]
        for i,(n,total) in enumerate(zip(count,sums)):
            blocks.append([i,i,float(n),float(total)])
            while len(blocks)>1 and blocks[-2][3]/blocks[-2][2]>blocks[-1][3]/blocks[-1][2]:
                b=blocks.pop();a=blocks.pop();blocks.append([a[0],b[1],a[2]+b[2],a[3]+b[3]])
        self.p=np.empty(len(self.x))
        for first,last,n,total in blocks:self.p[first:last+1]=total/n
        return self
    def predict(self,scores):return np.interp(scores,self.x,self.p)

class CalibratedClassifier:
    def __init__(self,base,calibrator):self.base=base;self.calibrator=calibrator
    def predict(self,X):return self.calibrator.predict(self.base.predict(X))
