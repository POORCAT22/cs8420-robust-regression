import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.sparse import csc_matrix
from sklearn.linear_model import Ridge, QuantileRegressor

f = ["ls", "ridge", "huber", "l1"]
#ridge implementation is (X@X + alpha D) theta = X@y, then diag
def ridge(x, y, alpha):
    pen = np.eye(x.shape[1])
    pen[-1, -1] = 0
    return np.linalg.solve(x.T @ x + alpha * pen, x.T @ y)

#iterative least squares for 
#step
def iter_ls_step(x, y, theta, delta):
    w = delta/np.maximum(np.abs(y-x@theta),delta)
    return np.linalg.solve(x.T@(w.reshape(-1,1)*x), x.T@(w*y))

#main least squares
def iter_ls(x,y,delta):
    theta=np.zeros(x.shape[1])
    for _ in range(10000):
        theta_n = iter_ls_step(x,y,theta,delta)
        if np.max(np.abs(theta_n - theta)) <= 1e-8: break #tolerance
        theta=theta_n
    return theta_n

#k-fold cross validation (k will be 5 for now) param tests
def cv(ft, x, y, ad):
    fld = np.arange(len(y))%5
    mae = []
    for v in ad: #these are the alphas/deltas in ridge&huber
        mae_inner = []
        for k in range(5):
            theta = ft(x[~(fld==k)], y[~(fld==k)], v)
            mae_inner.append(np.mean(np.abs(y[fld==k] - x[fld==k]@theta)))
        mae.append(np.mean(mae_inner))
    return ad[np.argmin(mae)]

def fit(x,y):
    alpha = cv(ridge,x,y,[0.01, 0.1, 1, 10, 100, 1000, 10000])
    delta = cv(iter_ls,x,y,[0.1, 0.25, 0.5, 1, 2, 4])
    return [ridge(x,y,0),ridge(x,y,alpha),iter_ls(x,y,delta),iter_ls(x,y,1e-6)],alpha,delta



#building the synthetic data
#defined in the proposal
rng = np.random.default_rng(0) #consistency
n,d=1000,5 #subject to change
x = rng.multivariate_normal(np.zeros(d), np.eye(d), n)
x = np.hstack([x,np.ones((n, 1))])
theta_star = np.ones(d + 1)
#pre-skew
y= x@theta_star+rng.standard_normal(n)
#outliers are defined as gamma*sigma over p of y
per,gamma=np.arange(51)/100, [3,9,33,99] #starting from 3 sigs, no real logic as to why 9/33/99
err = np.zeros((len(gamma),len(per),4))
for i, g in enumerate(gamma):
    for j,p in enumerate(per):
        y_skew = y.copy() #python hates [:]
        y_skew[:int(p*n)]+=g
        err[i,j]=[np.linalg.norm(theta-theta_star)/np.linalg.norm(theta_star) for theta in fit(x,y_skew)[0]]

#breakdown will just be referred to as 3x error, which seems fair to me at the very least
print("breakdown at", *(3*err[0,0]), " (3x error @ clean)")
for i, g in enumerate(gamma):
    print(f'gamma: {g}')
    print("percent, | ", *f," | @breakdown? ",*f)
    for j,p in enumerate(per):
        print(p,"      ",*err[i,j].round(4),"|",*(err[i,j]>3*err[0,0]))

# template copied off of matplotlib's lineplot/logscale example section
fig, ax = plt.subplots(figsize=(5, 2.7), layout="constrained")
for _, er in zip(f, err[1].T):
    ax.semilogy(per, er, label=_)
ax.set(xlabel="amount of y skewed", ylabel="relative L2 error", title=f"gamma=9")
ax.grid()
ax.legend()
fig.savefig("erroragainstpers.png")

#also templated
fig, ax = plt.subplots(figsize=(5, 2.7), layout="constrained")
for _, er in zip(f, err[:, 10].T):
    ax.loglog(gamma, er, label=_)
ax.set(xlabel="gamma (sigma shift multiplier)", ylabel="relative L2 error", title="p=.1")
ax.grid()
ax.legend()
fig.savefig("erroragainstgamma.png")


#CALIFORNIA HOUSING
# small edits to california housing, dropping na rows and capping home values, scaling home values
data = pd.read_csv("california_housing.csv").dropna()
xfeat = data.drop(columns=["median_house_value", "ocean_proximity"]).values
y = data["median_house_value"].values / 1e5
shuffler = rng.permutation(len(y))
train, test = shuffler[:int(0.8*len(y))], shuffler[int(0.8*len(y)):]
#zscore
x = (xfeat-xfeat[train].mean(0))/xfeat[train].std(0,ddof=1)
x = np.hstack([x, np.ones((len(y), 1))])
x_train, y_train, n = x[train], y[train], len(train)
theta, alpha, delta = fit(x_train, y_train)
print("mae,", *f)
print(*[np.mean(np.abs(y[test]-x[test]@t)).round(4) for t in theta])

#huber implementation 
def huber(theta):
    r = np.abs(y_train - x_train@theta)
    m = np.minimum(r, delta)
    return np.mean(m*(r - m/2))

def grad(theta):
    return -x_train.T@(delta/np.maximum(np.abs(np.abs(y_train - x_train@theta)),delta)*(y_train-x_train@theta))/n

#verification w/ library solvers
rdg = Ridge(alpha=alpha).fit(x_train[:, :-1], y_train)
med = QuantileRegressor(quantile=0.5, alpha=0).fit(csc_matrix(x_train[:, :-1]), y_train)
lib_refs = [np.linalg.lstsq(x_train, y_train)[0],
        np.append(rdg.coef_, rdg.intercept_),
        minimize(huber, np.zeros(9), jac=grad, tol=1e-12).x, #jac: our gradient
        np.append(med.coef_, med.intercept_)]
objf = [lambda t: np.sum((y_train-x_train@t)**2),
        lambda t: np.sum((y_train-x_train@t)**2)+alpha*np.sum(t[:-1]**2),
        huber,
        lambda t: np.mean(np.abs(y_train-x_train@t))]

#huber 
def solver(s):
    theta, huber_dif, times = np.zeros(9),[],[0]
    for _ in range(200000): # thresh lifted from hw2
        tstart=time.perf_counter()
        theta=s(theta)
        times.append(times[-1]+time.perf_counter()-tstart)
        huber_dif.append(huber(theta)-huber(lib_refs[2]))
        if huber_dif[-1] <= 1e-12: break #consider changing if too strict
    return theta, huber_dif, times[1:]

L = np.linalg.norm(x_train, 2)**2/n 
_, iter_ls_difs, iter_ls_times = solver(lambda t: iter_ls_step(x_train,y_train,t,delta))
gd_theta,gd_dif,gd_time = solver(lambda t: t-grad(t)/L)

print("verification, f, obj_diff, coef_err")
for m, t, vref, obj in zip(f + ["huber-gd"], theta + [gd_theta], lib_refs + [lib_refs[2]], objf + [huber]):
    print(m, abs(obj(t)-obj(vref)), np.max(np.abs(t-vref)))

#templated from matplotlib lineplot/logscale
fig, ax = plt.subplots(figsize=(5, 2.7), layout="constrained")
ax.loglog(range(1, len(iter_ls_difs)+1), iter_ls_difs, label="iter_ls")
ax.loglog(range(1, len(gd_dif)+1), gd_dif, label="gd")
ax.set(xlabel="iteration #", ylabel="huber difs", title="huber")
ax.grid()
ax.legend()
fig.savefig("difagainstiter.png")
 
#also templated
fig, ax = plt.subplots(figsize=(5, 2.7), layout="constrained")
ax.loglog(iter_ls_times, iter_ls_difs, label="iter_ls")
ax.loglog(gd_time, gd_dif, label="gd")
ax.set(xlabel="time (s)", ylabel="huber difs", title="huber")
ax.grid()
ax.legend()
fig.savefig("difagainsttime.png")

#templated off of matplotlib's scatter/colorbar examples
for m, t, thr in [("huber", theta[2], delta), ("l1", theta[3], 1e-6)]:
    lw = np.log10(thr/np.maximum(np.abs(y_train-x_train@t), thr))
    fig, ax = plt.subplots(figsize=(5, 2.7), layout="constrained")
    pts = ax.scatter(xfeat[train, -1], y_train, s=1, c=lw, vmax=np.percentile(lw, 99))
    fig.colorbar(pts, ax=ax, label="log iter_ls w")
    ax.set(xlabel="med. income (steps are 10k)", ylabel="med. house value (steps are 100k)", title=m)
    fig.savefig(f"weights{m}.png")


