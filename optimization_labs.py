"""SciPy: линейная, целочисленная, нелинейная и глобальная оптимизация."""
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint, minimize, differential_evolution
from scipy.optimize import linear_sum_assignment, least_squares, linprog


def run():
    weights=np.array([20,30,40,25,15,35,10,45,50,20])
    values=np.array([40,60,70,50,30,65,20,80,90,35])
    r=milp(-values,integrality=np.ones(10),bounds=Bounds(0,1),
           constraints=LinearConstraint(weights.reshape(1,-1),-np.inf,100))
    print("Knapsack chosen",np.where(r.x>.5)[0]+1,"weight",weights@r.x,"value",-r.fun)
    mu=np.array([.10,.12,.15]); sigma=np.array([[.04,.01,0],[.01,.09,.02],[0,.02,.16]])
    p=minimize(lambda w:w@sigma@w,[1/3]*3,method="SLSQP",bounds=[(0,1)]*3,
        constraints=[{"type":"eq","fun":lambda w:w.sum()-1},{"type":"ineq","fun":lambda w:mu@w-.12}])
    print("Portfolio",p.x,"variance",p.fun,"return",mu@p.x)
    f=lambda x:10*len(x)+np.sum(x*x-10*np.cos(2*np.pi*x))
    global_result=differential_evolution(f,[(-5.12,5.12)]*5,seed=42)
    local=minimize(f,np.ones(5),method="BFGS")
    print("Rastrigin global/local",global_result.x,global_result.fun,local.x,local.fun)
    cost=np.array([[43.5,45.5,43.4,46.5,46.3],[47.1,42.1,39.1,44.1,47.8],
        [48.4,49.6,42.1,44.5,50.4],[38.2,36.8,43.2,41.2,37.2]])
    rows,cols=linear_sum_assignment(cost); print("Assignments",list(zip(rows,cols)),"total",cost[rows,cols].sum())
    t=np.linspace(0,5,100); rng=np.random.default_rng(42)
    y=1.5+2*np.exp(-.3*t)+rng.normal(0,.2,len(t))
    fit=least_squares(lambda q:q[0]+q[1]*np.exp(q[2]*t)-y,[1,1,-.1])
    print("Fit a,b,c",fit.x)
    supply=np.array([100,150,100]); demand=np.array([80,90,100,80])
    c=np.array([[4,8,6,5],[3,7,5,6],[5,9,4,7]]).ravel()
    A=[]; b=[]
    for i in range(3):
        row=np.zeros((3,4)); row[i,:]=1; A.append(row.ravel()); b.append(supply[i])
    Aeq=[]; beq=[]
    for j in range(4):
        row=np.zeros((3,4)); row[:,j]=1; Aeq.append(row.ravel()); beq.append(demand[j])
    tr=linprog(c,A_ub=A,b_ub=b,A_eq=Aeq,b_eq=beq,bounds=(0,None),method="highs")
    print("Transport plan",tr.x.reshape(3,4),"cost",tr.fun)


if __name__=="__main__": run()
