#!/usr/bin/env python3
"""Independent adversarial audit of paper. Never imports or writes ../paper.

Exact rational constrained matrix minimization on compressed mass locations is
used instead of the submitted branch-admittance implementation. Finite tests
cannot establish infinite recurrence or global priority. Run from any directory:
    python3 verify_independent.py
The transcript is written beside this script, including any failed assertion.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import contextlib
import hashlib
import json
import math
import random
import sys
import time
import traceback
import numpy as np
from scipy.linalg import solve

HERE = Path(__file__).resolve().parent
SEED = 5250508
RNG = random.Random(SEED)
STATS = {}


def emit(name, obj):
    STATS[name] = obj
    print(name + ': ' + json.dumps(obj, sort_keys=True), flush=True)


def rational_solve(matrix, rhs):
    """Generic Gaussian elimination over Q; no network recursion."""
    n = len(rhs)
    aug = [[F(v) for v in row] + [F(b)] for row, b in zip(matrix, rhs)]
    for k in range(n):
        pivot = next(i for i in range(k, n) if aug[i][k])
        aug[k], aug[pivot] = aug[pivot], aug[k]
        for i in range(k + 1, n):
            mult = aug[i][k] / aug[k][k]
            if mult:
                for j in range(k, n + 1):
                    aug[i][j] -= mult * aug[k][j]
    ans = [F(0)] * n
    for i in range(n - 1, -1, -1):
        ans[i] = (aug[i][n] - sum(aug[i][j]*ans[j] for j in range(i+1,n))) / aug[i][i]
    return ans


def constrained_mass_energy(masses, t, walls=None):
    """Exact Schur complement with f(0)=1.

    Between mass sites the minimizing voltage is linear, giving conductance
    1/(distance). Infinite zero tails have infimum energy zero. If walls=(L,R),
    both wall voltages are zero. Values and energy are computed independently
    of any characteristic length. All finite masses, gaps and t are rational.
    """
    masses = {j:F(a) for j,a in masses.items() if a}
    assert all(a >= 0 for a in masses.values()) and t >= 0
    if walls:
        assert walls[0] < 0 < walls[1]
        assert all(walls[0] < j < walls[1] for j in masses)
    sites = sorted(set(masses) | {0})
    n = len(sites)
    root = sites.index(0)
    mat = [[F(0) for _ in sites] for _ in sites]
    for i,j in enumerate(sites):
        mat[i][i] += t*masses.get(j,0)
    for i in range(n-1):
        c = F(1, sites[i+1]-sites[i])
        mat[i][i] += c; mat[i+1][i+1] += c
        mat[i][i+1] -= c; mat[i+1][i] -= c
    if walls:
        mat[0][0] += F(1, sites[0]-walls[0])
        mat[-1][-1] += F(1, walls[1]-sites[-1])
    free = [i for i in range(n) if i != root]
    vals = [F(1)] * n
    if free:
        sub = [[mat[i][j] for j in free] for i in free]
        sol = rational_solve(sub, [-mat[i][root] for i in free])
        for i,v in zip(free,sol): vals[i]=v
    energy = sum(t*masses.get(j,0)*v*v for j,v in zip(sites,vals))
    energy += sum((vals[i+1]-vals[i])**2/F(sites[i+1]-sites[i]) for i in range(n-1))
    if walls:
        energy += vals[0]**2/F(sites[0]-walls[0]) + vals[-1]**2/F(walls[1]-sites[-1])
    assert energy == sum(mat[root][i]*vals[i] for i in range(n))
    assert all(0 <= v <= 1 for v in vals)
    return energy


def first_crossing(masses,t):
    """Search intervals of constant cumulative mass using integer arithmetic."""
    by_radius = {}
    for j,a in masses.items():
        if a: by_radius[abs(j)] = by_radius.get(abs(j),F(0))+F(a)
    assert t > 0 and sum(by_radius.values()) > 0
    events = sorted(by_radius)
    cumulative = by_radius.get(0,F(0))
    start = 1
    for radius in [r for r in events if r >= 1]:
        if cumulative:
            target = F(1)/(t*cumulative)
            candidate = max(start, -(-target.numerator//target.denominator))
            if candidate < radius: return candidate
        cumulative += by_radius[radius]
        start = radius
        if t*start*cumulative >= 1: return start
    target = F(1)/(t*cumulative)
    return max(start,-(-target.numerator//target.denominator))


def mass_inside(masses,n):
    return sum((F(a) for j,a in masses.items() if abs(j)<=n),F(0))


def check_case(masses,t):
    n = first_crossing(masses,t)
    assert t*n*mass_inside(masses,n) >= 1
    if n>1: assert t*(n-1)*mass_inside(masses,n-1) < 1
    q = constrained_mass_energy(masses,t)
    assert q > 0
    for r,a in masses.items():
        if a: assert q >= t*a/(1+abs(r)*t*a)
    if n>=2:
        assert F(1,4) <= n*q <= 4, (masses,t,n,q)
        potential = sum((t*F(a)*max(F(0),1-F(abs(j),n))**2 for j,a in masses.items()),F(0))
        tent = F(2,n)+potential
        assert q <= tent <= F(4,n)
        assert tent <= F(2,n)+t*mass_inside(masses,n-1)
    return n,q


def exact_adversaries():
    count=0; lo=None; hi=None; longest=0; families={}
    def run(masses,t,family):
        nonlocal count,lo,hi,longest
        n,q=check_case(masses,t)
        count+=1;families[family]=families.get(family,0)+1
        longest=max(longest,n)
        if n>=2:
            nq=n*q;lo=nq if lo is None else min(lo,nq);hi=nq if hi is None else max(hi,nq)
    for vals in product([0,1,10],repeat=5):
        if not any(vals):continue
        masses=dict(zip(range(-2,3),map(F,vals)))
        for t in [F(1,10**8),F(1,23),F(1,2),F(1),F(10**6)]:
            run(masses,t,'exhaustive_5_rows')
    for case in range(180):
        sites=RNG.sample(list(range(-50,51)),RNG.randint(1,9))
        if case%3==0: sites=[abs(j)+1 for j in sites]
        masses={j:F(10)**RNG.randint(-35,35) for j in sites}
        for t in [F(10)**RNG.randint(-50,15),F(1,137)]:run(masses,t,'sparse_one_sided_random')
        r=RNG.randint(1,70); A=mass_inside(masses,r)
        if A:
            threshold=1/(r*A)
            for scale in [F(999,1000),F(1),F(1001,1000)]:run(masses,threshold*scale,'threshold_equalities')
    for sign in [-1,1]:
        masses={sign*2**(2*k):F(10)**(6*k-10) for k in range(1,9)}
        for e in range(-60,1,4):run(masses,F(10)**e,'exponentially_spaced_one_side')
        masses={(-1)**k*2**(2*k):F(10)**(7*k-12) for k in range(1,9)}
        for e in range(-60,1,4):run(masses,F(10)**e,'alternating_sparse_sides')
    extreme={10**300:F(10)**500,-10**150:F(10)**-300,0:F(10)**-400}
    for e in [-1000,-600,-301,-100,0]:run(extreme,F(10)**e,'arbitrary_precision_extreme')
    emit('exact_capacity',{'cases':count,'families':families,'min_nq':float(lo),'max_nq':float(hi),
                           'longest_n_digits':len(str(longest)),
                           'arithmetic':'Fraction; all bounds and crossing comparisons exact'})
    # Negative controls: reject tempting strengthenings outside their hypotheses.
    q=constrained_mass_energy({0:F(100)},F(1))
    assert first_crossing({0:F(100)},F(1))==1 and q>4
    far={2:F(10**20)};n=first_crossing(far,F(1))
    assert n==2 and mass_inside(far,n)>F(1,n-1)
    emit('negative_controls',{'n1_upper_bound_rejected':True,'replace_A_n_minus_1_by_A_n_rejected':True,
                              'note':'Neither invalid strengthening is used by main.tex.'})


def independent_dense_checks():
    err=0.;cases=0
    for N in range(0,8):
        for k in range(12):
            masses={j:F(RNG.randint(0,30),7) for j in range(-N,N+1)}
            t=F(RNG.randint(1,20),11)
            sites=list(range(-N,N+1));d=2*N+1
            H=np.diag([2+float(t*masses[j]) for j in sites])
            if d>1: H+=np.diag(-np.ones(d-1),1)+np.diag(-np.ones(d-1),-1)
            rhs=np.zeros(d);rhs[N]=1
            qd=1/solve(H,rhs,assume_a='pos')[N]
            qr=float(constrained_mass_energy(masses,t,(-N-1,N+1)))
            err=max(err,abs(qd-qr));assert math.isclose(qd,qr,rel_tol=2e-13,abs_tol=2e-13)
            cases+=1
    monotone=0
    for masses in [{7:F(10**5)}, {-3:F(7),8:F(1,5)}, {0:F(1)}]:
        t=F(1,17);q=constrained_mass_energy(masses,t);prev=None
        radius=max(abs(j) for j in masses)
        for N in [radius,radius+1,radius+5,radius+50,radius+500]:
            qN=constrained_mass_energy(masses,t,(-N-1,N+1))
            assert qN>=q
            if prev is not None: assert qN<=prev
            # Extend the zero-tail optimizer by linear tails to the walls.
            assert qN-q <= F(2,N+1-radius)
            prev=qN;monotone+=1
        assert constrained_mass_energy(masses,2*t)>=q
    emit('dense_and_strip_limits',{'dense_cases':cases,'max_abs_error':err,'exact_strip_brackets':monotone})


def printed_fractions_and_submission_defect():
    printed = [([1],F(2,7)),([0,0,3],F(6,13)),
               ([5,0,0,0,0],F(10,27)),([1,2,0,4,3],F(28348,26781)),
               ([0,0,0,2,0,0,0],F(4,7))]
    for arr,expected in printed:
        N=len(arr)//2
        assert constrained_mass_energy(dict(zip(range(-N,N+1),map(F,arr))),F(2,7))==expected
    for d in [0,1,2,63,10**100]:
        t=F(2,7);b=F(3)
        assert constrained_mass_energy({d:b},t)==t*b/(1+d*t*b)
    # Emulate only the submitted helper's round-then-rationalize tail step.
    # Every array entry is exactly representable; information is lost in SUM.
    arr=[1.,1e16,0.]
    tf=1e-20
    rounded_total=float(arr[1])+float(arr[0])+float(arr[2])
    z=F.from_float(tf)*F.from_float(rounded_total)
    reported=-(-z.denominator//z.numerator)
    masses={-1:F.from_float(arr[0]),0:F.from_float(arr[1]),1:F.from_float(arr[2])}
    actual=first_crossing(masses,F.from_float(tf))
    assert (reported,actual)==(10001,10000)
    assert F.from_float(tf)*(reported-1)*mass_inside(masses,reported-1)>=1
    # The same actual crossing holds when t is the intended exact decimal.
    assert first_crossing(masses,F(1,10**20))==10000
    assert repaired_array_crossing(arr,tf)==actual
    for trial in range(200):
        N=RNG.randint(0,12)
        aa=[F(10)**RNG.randint(-25,25) if RNG.random()<.3 else F(0) for _ in range(2*N+1)]
        if not any(aa):aa[N]=F(1)
        tt=F(10)**RNG.randint(-40,10)
        sparse=dict(zip(range(-N,N+1),aa))
        assert repaired_array_crossing(aa,tt)==first_crossing(sparse,tt)
    emit('submission_defect',{'printed_fractions_verified':len(printed),
         'single_mass_exact_cases':5,'array_a':arr,'t':tf,
         'rounded_mass':str(F.from_float(rounded_total)),
         'exact_mass':str(sum(masses.values())),
         'submitted_tail_rule_n':reported,'exact_n':actual,
         'replacement_crossing_comparisons':201,
         'impact':'Supporting crossing helper is not universally exact; analytical theorem unaffected.'})


def repaired_array_crossing(a,t):
    """Replacement in main.tex; exact for the supplied binary floats/Q."""
    def rational(v):
        if isinstance(v,F):return v
        if isinstance(v,int):return F(v)
        return F.from_float(float(v))
    N=len(a)//2
    assert len(a)==2*N+1
    tt=rational(t)
    aa=[rational(v) for v in a]
    assert tt>0 and all(v>=0 for v in aa)
    A=aa[N]
    for n in range(1,N+1):
        A+=aa[N-n]+aa[N+n]
        if tt*n*A>=1:return n
    assert A>0
    z=tt*A
    return max(N+1,(z.denominator+z.numerator-1)//z.numerator)


def markov_cylinders():
    largest=0.;cases=0;rows=[]
    environments=[{0:F(1)}, {-2:F(0),-1:F(0),0:F(0),1:F(3),2:F(100)},
                  {-2:F(7),-1:F(0),0:F(1,10),1:F(8),2:F(0)}]
    for a in environments:
        N=max(0,max(abs(j) for j in a));h=2*N+1
        for W in [3,4,7,12]:
            dim=W*h;P=np.zeros((dim,dim));L=np.zeros_like(P)
            idx=lambda x,j: (x%W)*h+j+N
            for x in range(W):
                for j in range(-N,N+1):
                    aa=float(a.get(j,0));p=1/(2*(1+aa));u=idx(x,j)
                    L[u,u]=2+2*aa
                    for dx in [-1,1]:
                        v=idx(x+dx,j);P[u,v]+=aa*p;L[u,v]-=aa
                    for dj in [-1,1]:
                        if -N<=j+dj<=N:
                            v=idx(x,j+dj);P[u,v]+=p;L[u,v]-=1
            o=idx(0,0);rhs=np.eye(dim)[:,o];p0=1/(2*(1+float(a.get(0,0))))
            G=solve(np.eye(dim)-P,rhs)[o];R=solve(L,rhs,assume_a='pos')[o]
            spectral=0.
            for k in range(W):
                t=4*math.sin(math.pi*k/W)**2
                H=np.diag([2+t*float(a.get(j,0)) for j in range(-N,N+1)])
                if h>1:H+=np.diag(-np.ones(h-1),1)+np.diag(-np.ones(h-1),-1)
                spectral+=solve(H,np.eye(h)[:,N],assume_a='pos')[N]/W
            error=max(abs(p0*G-R),abs(R-spectral));largest=max(largest,error)
            assert error<2e-12
            assert np.max(P.sum(axis=1))<=1+1e-14
            cases+=1;rows.append([N,W,p0*G])
    # N=0 has an independent closed form on the infinite horizontal strip.
    for aa in [0,1,F(1,100),100]:
        a0=float(aa);expected=1/(2*math.sqrt(1+2*a0))
        theta=(np.arange(200000)+.5)*2*math.pi/200000
        integral=float(np.mean(1/(2+4*a0*np.sin(theta/2)**2)))
        assert abs(integral-expected)<2e-13
    emit('markov_network_fourier',{'cases':cases,'max_abs_error':largest,'rows_N_W_p0G':rows,
                                  'infinite_N0_quadrature_cases':4})


def layer_cake_and_conversion():
    errors=[];cases=0
    for masses in [{17:F(10**8)}, {-4:F(1,10),0:F(3),32:F(10**9)}, {0:F(1,10**20)}]:
        K=250;eps=.37
        # n is capped at K+1; enumerate all crossing regions, not indicator heights.
        thresholds=[]
        for k in range(1,K+1):
            A=mass_inside(masses,k)
            thresholds.append(float('inf') if A==0 else 1/math.sqrt(float(k*A)))
        cuts=sorted(set([0.,eps]+[b for b in thresholds if 0<b<eps]))
        integral=0.
        for l,r in zip(cuts,cuts[1:]):
            theta=(l+r)/2
            # Crossing search here deliberately uses a direct integer scan.
            crossing=next((k for k in range(1,K+1) if theta*theta*k*float(mass_inside(masses,k))>=1),K+1)
            integral+=(r-l)*crossing
        rhs=eps+math.fsum(min(eps,b) for b in thresholds)
        errors.append(abs(integral-rhs));assert abs(integral-rhs)<2e-11;cases+=1
        for k in range(1,100):
            A=mass_inside(masses,k)
            if A:
                t=1/(k*A)
                assert first_crossing(masses,t)<=k
                assert (first_crossing(masses,t)>k)==(t*k*A<1)
    rng=np.random.default_rng(SEED)
    minimum=float('inf')
    for case in range(30):
        weights=np.where(rng.random(2000)<.98,0.,10.**rng.uniform(-12,20,2000))
        if case==0:weights[:]=0
        A=np.cumsum(weights);ns=np.arange(1,2001);B=2*A+4*ns+2
        terms=1/np.sqrt(ns*B)
        assert np.all(terms>=2/B-1e-15)
        for n in range(2,2001,13):
            lhs=math.fsum(terms[math.ceil(n/2)-1:n]);bound=.5*math.sqrt(n/B[n-1])
            minimum=min(minimum,lhs/bound);assert lhs+1e-15>=bound
            if B[n-1]>=8*n+4:assert A[n-1]>=B[n-1]/4
    theta=np.linspace(0,math.pi,300001);t=4*np.sin(theta/2)**2
    assert np.all(t<=theta**2+1e-14)
    assert np.all(t+1e-14>=4*theta**2/math.pi**2)
    emit('tonelli_and_A_B',{'integrals':cases,'max_error':max(errors),'block_min_ratio':minimum,
                            'zero_initial_mass_checked':True,'strict_threshold_equalities_checked':True,
                            'trig_samples':len(theta)})


def log_example_and_cutoffs():
    n=np.arange(1,300001,dtype=float);ell=1+np.log1p(n)
    A=1+2*np.cumsum(ell**2);B=2*A+4*n+2;ratio=B/(n*ell**2)
    assert np.all((ratio[1:]>=.5)&(ratio[1:]<=12))
    # Direct edge enumeration with exact rational cutoff values avoids overlap
    # artifacts from subtracting separately rounded floating point arrays.
    M=5;HH=2**(M+1);WW=(M+2)*HH
    x=np.arange(-WW,WW+1);y=np.arange(-HH,HH+1)
    gx=[];gy=[];energies=[]
    for m in range(M+1):
        H=2**m;W=(m+1)*H;OH=2*H;OW=(m+2)*OH
        # Integer numerators on a common denominator H*(m+3).
        den=H*(m+3)
        nums=np.maximum(0,np.minimum(den,np.minimum((OW-np.abs(x))[None,:],
                               ((OH-np.abs(y))*(m+3))[:,None])))
        dx=np.diff(nums,axis=1);dy=np.diff(nums,axis=0)
        gx.append(dx);gy.append(dy)
        horizontal=float(np.sum((dx.astype(float)/den)**2*(1+np.log1p(np.abs(y)))[:,None]**2))
        vertical=float(np.sum((dy.astype(float)/den)**2))
        aH=float(np.sum((1+np.log1p(np.arange(-OH,OH+1).__abs__()))**2))
        hb=2*OW/(OW-W)**2*aH;vb=2*OH*(2*OW+1)/(OH-H)**2
        assert horizontal<=hb+1e-12 and vertical<=vb+1e-12
        assert aH<=5*H*(m+3)**2 and hb<=20*(m+2) and vb<=18*(m+2)
        assert horizontal+vertical<=38*(m+2)
        energies.append(horizontal+vertical)
    assert np.max(np.count_nonzero(np.stack(gx),axis=0))==1
    assert np.max(np.count_nonzero(np.stack(gy),axis=0))==1
    S=math.fsum(1/(m+2) for m in range(M+1))
    combined=math.fsum(E/(m+2)**2 for m,E in enumerate(energies))/S**2
    assert combined<=38/S
    emit('log_example',{'bound_samples':len(n),'min_B_nL2':float(min(ratio[1:])),
                        'max_B_nL2':float(max(ratio[1:])), 'cutoff_energies':energies,
                        'integer_gradient_supports_disjoint':True,'combined_energy':combined,
                        'upper_bound':38/S,'infinite_series_status':'Established analytically in referee, not by these samples.'})


def arbitrary_environments():
    # Diagnostic killed tridiagonal solves on longer asymmetric/block profiles.
    # For infinite environments q_N is only an upper bound on q; these do NOT
    # treat a killed truncation as the full capacity or infer recurrence.
    N=4096;j=np.arange(-N,N+1);r=np.abs(j).astype(float)
    profiles={
        'one_sided_log2':np.where(j>0,(1+np.log1p(r))**2,0.),
        'one_sided_exponential':np.where(j>0,np.exp(np.minimum(r/16,600)),0.),
        'alternating_dyadic_blocks':np.where(j!=0,np.where((np.floor(np.log2(1+r)).astype(int)%2)==0,1e12,1e-12),0.),
        'opposite_sides_alternating_blocks':np.where(((j>0)&((np.floor(np.log2(1+r)).astype(int)%2)==0))|((j<0)&((np.floor(np.log2(1+r)).astype(int)%2)==1)),1e10,0.),
    }
    rows={}
    from scipy.linalg import solve_banded
    for label,a in profiles.items():
        A=a[N]+np.cumsum(a[N+1:]+a[N-1::-1]);records=[]
        for t in [1e-18,1e-12,1e-8,1e-4]:
            cross=np.flatnonzero(t*np.arange(1,N+1)*A>=1)
            if not len(cross):continue
            n=int(cross[0])+1
            band=np.zeros((3,len(j)));band[1]=2+t*a;band[0,1:]=-1;band[2,:-1]=-1
            rhs=np.zeros(len(j));rhs[N]=1
            qN=1/solve_banded((1,1),band,rhs)[N]
            # Only the proved full-capacity lower bound and the tent upper bound
            # (when its support fits the strip) apply directly to this q_N.
            assert n*qN>=.25-1e-8
            if n>=2:assert n*qN<=4+1e-8
            records.append({'t':t,'n':n,'nq_killed':float(n*qN)})
        rows[label]=records
    emit('long_asymmetric_blocks',rows)


def exact_return_checks():
    def calc(pfun):
        dist={(0,0):F(1)};ret=[]
        for step in range(1,11):
            nxt={}
            for (x,y),v in dist.items():
                p=pfun(y)
                for point,pr in [((x,y-1),p),((x,y+1),p),((x-1,y),F(1,2)-p),((x+1,y),F(1,2)-p)]:
                    nxt[point]=nxt.get(point,F(0))+v*pr
            assert sum(nxt.values())==1
            dist=nxt
            if step%2==0:ret.append(dist.get((0,0),F(0)))
            else:assert dist.get((0,0),0)==0
        return ret
    simple=calc(lambda j:F(1,4));comb=calc(lambda j:F(1,4) if j==0 else F(1,2))
    for k,pr in enumerate(simple,1):assert pr==F(math.comb(2*k,k)**2,16**k)
    assert [str(v) for v in comb[:4]]==['3/8','31/128','187/1024','4859/32768']
    emit('exact_returns',{'simple':[str(v) for v in simple],'comb':[str(v) for v in comb]})


def main():
    print('paper independent hostile audit; seed='+str(SEED),flush=True)
    print('No paper module imported or executed. No file under paper is written.',flush=True)
    exact_adversaries();independent_dense_checks();printed_fractions_and_submission_defect();markov_cylinders()
    layer_cake_and_conversion();log_example_and_cutoffs();arbitrary_environments();exact_return_checks()
    emit('status','ALL_INDEPENDENT_CHECKS_PASSED; SUBMISSION_CROSSING_DEFECT_CONFIRMED')


if __name__=='__main__':
    started=time.monotonic()
    with (HERE/'audit_output.txt').open('w',buffering=1) as out:
        class Tee:
            def write(self,s):sys.__stdout__.write(s);out.write(s)
            def flush(self):sys.__stdout__.flush();out.flush()
        with contextlib.redirect_stdout(Tee()),contextlib.redirect_stderr(Tee()):
            try:main()
            except BaseException:
                traceback.print_exc();raise
            finally:print('elapsed_seconds: %.3f'%(time.monotonic()-started),flush=True)
