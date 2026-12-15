# openRE, Celia problem, Ireson et al. (2023), GPL-3.0, see LICENSE_openRE.
# https://github.com/amireson/openRE/blob/34f7feed0894f3ca2138b4c8826b820b62135f5e/celiaproblem/iresonsolution/Richards.py
# Modified 2026-12-15 for Table D.2. Use NumPy without JIT, set both VODE
# tolerances to 1e-9, allow 10000 internal steps and check solver status.

# 01_header.py
import numpy as np
import pandas as pd
import time
from scipy.integrate import ode, solve_ivp


# 03_celiaprops.py
def CFun(psi,pars):
    x3=(pars['alpha']+np.abs(psi)**pars['beta'])**2.
    x2=pars['alpha']/x3
    x1=pars['beta']*np.abs(psi)**(pars['beta']-1)*x2
    C=(pars['thetaS']-pars['thetaR'])*x1
    return C

def KFun(psi,pars):
    x2=pars['A']+np.abs(psi)**pars['gamma']
    x1=pars['A']/x2
    K=pars['Ks']*x1
    return K

def thetaFun(psi,pars):
    x3=pars['alpha']+np.abs(psi)**pars['beta']
    x2=pars['alpha']/x3
    x1=(pars['thetaS']-pars['thetaR'])*x2
    theta=pars['thetaR']+x1
    return theta


# 04_Cinv_AN.py
def CinvFun(psi,psi_n,pars):
    Cinv=1/CFun(psi,pars)
    return Cinv

# 05_BC_t1t1.py
def BoundaryFluxes(BC_T,BC_B,pars,dz,psiTn,psiBn):
    # Inputs:
    #  BC_T = specified flux at surface or specified pressure head at surface;
    #  BC_B = specified flux at base or specified pressure head at base;
    #  pars = soil hydraulic properties
    # psiTn = pressure head at node 0 (uppermost node)
    # psiBn = pressure head at node -1 (lowermost node)

    # Upper BC: Type 1 specified pressure head
    psiT=BC_T
    Kin=(KFun(np.array([psiT]),pars)+KFun(np.array([psiTn]),pars))/2.
    qT=-Kin[0]*((psiTn-psiT)/dz-1.)

    # Lower BC: Type 1 specified pressure head
    psiB=BC_B
    Kout=(KFun(np.array([psiBn]),pars)+KFun(np.array([psiB]),pars))/2.
    qB=-Kout[0]*((psiB-psiBn)/dz-1.)

    return qT,qB

# 06_richardsFlux.py
# Functions called by the ODE solver:
def odefun_blockcentered(t,DV,pars,n,BC_T,BC_B,dz,psi_n):
    return odefuncall(t,DV,pars,n,BC_T,BC_B,dz,psi_n)

def odefuncall(t,DV,pars,n,BC_T,BC_B,dz,psi_n):

    # In this function, we use a block centered grid approch, where the finite difference
    # solution is defined in terms of differences in fluxes.

    # Unpack the dependent variable:
    QT=DV[0]
    QB=DV[-1]
    psi=DV[1:-1]
    psi_n=psi_n[1:-1]

    #qT=np.interp(t,tT,qT)
    q=np.zeros(n+1)
    K=np.zeros(n+1)

    K=KFun(psi,pars)
    Kmid=(K[1:]+K[:-1])/2.

    # Boundary fluxes:
    qT,qB=BoundaryFluxes(BC_T,BC_B,pars,dz,psi[0],psi[-1])
    q[0]=qT
    q[-1]=qB

    # Internal nodes
    q[1:-1]=-Kmid*((psi[1:]-psi[:-1])/dz-1)

    # Continuity
    Cinv=CinvFun(psi,psi_n,pars)
    dpsidt=-Cinv*(q[1:]-q[:-1])/dz

#    # Change in cumulative fluxes:
#    dQTdt=qT
#    dQBdt=qB

    # Pack up dependent variable:
    dDVdt=np.hstack((np.array([qT]),dpsidt,np.array([qB])))

    return dDVdt


# 08_solve_ode_RF_BDF.py
def run_RE(dt,t,dz,zN,n,psi0,BC_T,BC_B,parsIN):
    # 4. scipy function "ode", with the jacobian, solving one step at a time:

    pars=dict(parsIN)

    DV=np.zeros((len(t),n+2))
    DV[0,0]=0.       # Cumulative inflow
    DV[0,-1]=0.      # Cumulative outflow
    DV[0,1:-1]=psi0  # Matric potential

    r = ode(odefun_blockcentered)
    r.set_integrator('vode',method='BDF',uband=1,lband=1,nsteps=10000,rtol=1e-9,atol=1e-9)

    tic=time.time()
    for i,ti in enumerate(t[:-1]):
        r.set_initial_value(DV[i,:], 0)

        params=(pars,n,BC_T[i],BC_B[i],dz,DV[i,:])
        #r.set_jac_params(*params)
        r.set_f_params(*params)
        r.integrate(dt)
        if not r.successful():
            raise RuntimeError(f'Integration failed at {ti} s')
        DV[i+1,:]=r.y

    runtime=time.time()-tic
    print('ode, with jac runtime = %.2f seconds'%(runtime))

    # Unpack output:
    QT=DV[:,0]
    QB=DV[:,-1]
    psi=DV[:,1:-1]
    qT=np.hstack([0,np.diff(QT)])/dt
    qB=np.hstack([0,np.diff(QB)])/dt

    # Water balance terms
    theta=thetaFun(psi.reshape(-1),pars)
    theta=np.reshape(theta,psi.shape)
    S=np.sum(theta*dz,1)

    # Pack output into a dataframe:
    WB=pd.DataFrame(index=t)
    WB['S']=S
    WB['QIN']=qT
    WB['QOUT']=qB

    return psi,WB,runtime
