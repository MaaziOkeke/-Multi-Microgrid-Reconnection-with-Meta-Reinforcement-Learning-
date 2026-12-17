import numpy as np
from mg_resync_env_pandapower import MicrogridResyncEnv as Native
class MicrogridResyncEnv(Native):
 def __init__(self,*args,**kwargs):
  kwargs["feasibility_gate"]=True;super().__init__(*args,**kwargs)
 def step(self,action):
  self._before_soc=(self.soc_b,self.soc_e);self._before_t=self.t
  obs,r,done,info=super().step(action)
  info['converged']=bool(self.net.converged)
  for field,idx,col in [('P_B',self.bess_idx,'p_mw'),('Q_B',self.bess_idx,'q_mvar'),('P_E',self.ev_idx,'p_mw'),('Q_E',self.ev_idx,'q_mvar')]:info[field]=float(self.net.sgen.at[idx,col])
  info.update(soc_b=self.soc_b,soc_e=self.soc_e,dg_status=self.dg_status,dg_feasible=self.dg_status in ['ACCEPTED','CONNECTED'],curtailed_renewable_mw=0.)
  return obs,r,done,info
 def _reward(self,pb,qb,pe,qe,converged):
  return super()._reward(float(self.net.sgen.at[self.bess_idx,'p_mw']),float(self.net.sgen.at[self.bess_idx,'q_mvar']),float(self.net.sgen.at[self.ev_idx,'p_mw']),float(self.net.sgen.at[self.ev_idx,'q_mvar']),bool(self.net.converged))
 def _feasibility_gate(self,max_iter=30,tol=1e-6):
  self.dg_status='CONNECTED' if not self.islanded else 'UNCHECKED';self.corrective_solves=0
  if not self.islanded:return 0.
  requested=float(self.net.load.p_mw.sum());lo=float(self.net.gen.at[self.dg_idx,'min_p_mw']);hi=float(self.net.gen.at[self.dg_idx,'max_p_mw'])
  def dg():return float(self.net.res_gen.at[self.dg_idx,'p_mw'])
  def solve():
   soc=(self.soc_b,self.soc_e);self._run_pf();self.corrective_solves+=1;assert soc==(self.soc_b,self.soc_e)
  if not self.net.converged:self.dg_status='AC_FAILED';return 0.
  # Validated proportional P/Q upper-bound routine, unchanged iteration budget.
  for iteration in range(max_iter+1):
   if not self.net.converged:self.dg_status='AC_FAILED';break
   v=dg()
   if not np.isfinite(v):self.dg_status='NONFINITE_DG';break
   if v<=hi+tol:break
   total=float(self.net.load.p_mw.sum())
   if total<=1e-9 or iteration==max_iter:self.dg_status='UPPER_UNRESOLVED';break
   factor=max(0.,(total-(v-hi))/total);self.net.load['p_mw']*=factor;self.net.load['q_mvar']*=factor;solve()
  # Fixed-Q native storage absorption, battery first, EV second. No renewable actuator.
  if self.net.converged and dg()<lo-tol:
   eta=float(self._ev_availability(self._before_t))
   specs=[(self.bess_idx,self.S_B,self._before_soc[0],self.E_B,self.soc_b_min,self.soc_b_max,self.eff_b),(self.ev_idx,self.S_E*eta,self._before_soc[1],max(self.E_E_full*eta,1e-6),self.soc_e_min,self.soc_e_max,self.eff_e)]
   for idx,S,soc,E,mn,mx,eff in specs:
    if dg()>=lo-tol:break
    old=float(self.net.sgen.at[idx,'p_mw']);q=float(self.net.sgen.at[idx,'q_mvar']);minp=self._project_soc(-np.sqrt(max(0.,S*S-q*q)),soc,E,mn,mx,eff)
    if minp>=old-1e-12:continue
    self.net.sgen.at[idx,'p_mw']=minp;solve()
    if not self.net.converged:break
    if dg()>=lo:
     left=minp;right=old
     for _ in range(32):
      mid=(left+right)/2;self.net.sgen.at[idx,'p_mw']=mid;solve()
      if not self.net.converged:break
      if dg()>=lo:left=mid
      else:right=mid
     self.net.sgen.at[idx,'p_mw']=left;solve()
   # Commit SoCs from pre-dispatch state and FINAL delivered powers once.
   pb=float(self.net.sgen.at[self.bess_idx,'p_mw']);pe=float(self.net.sgen.at[self.ev_idx,'p_mw'])
   self.soc_b=float(np.clip(self._before_soc[0]-pb*self.dt_h/self.E_B*self.eff_b,self.soc_b_min,self.soc_b_max))
   self.soc_e=float(np.clip(self._before_soc[1]-pe*self.dt_h/max(self.E_E_full*eta,1e-6)*self.eff_e,self.soc_e_min,self.soc_e_max))
  if not self.net.converged:self.dg_status='AC_FAILED'
  elif not np.isfinite(dg()):self.dg_status='NONFINITE_DG'
  elif dg()<lo-tol:self.dg_status='LOWER_UNRESOLVED_NO_CURTAILMENT_ACTUATOR'
  elif dg()>hi+tol:self.dg_status='UPPER_UNRESOLVED'
  else:self.dg_status='ACCEPTED'
  return max(0.,requested-float(self.net.load.p_mw.sum()))
