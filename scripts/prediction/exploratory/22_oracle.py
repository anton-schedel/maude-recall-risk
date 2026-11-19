"""EXPLORATORY: ceiling of the alarm-list metric. Oracle score = knows the next initiation (sooner = higher), same
device listing, 12 m cooldown, 12 m catch window, validation recalls 2018-2020, panel_D_all universe."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"scripts/prediction")
from pred_eval import alarm_precision, event_coverage, summary, top_k_new
from pred_rules import PRED, VAL_START_MI, VAL_END_MI, mi_to_day
BOX=["firm_key","product_code"]; AS=VAL_START_MI-12; END=mi_to_day(VAL_END_MI+1)-1
P=pd.read_parquet(PRED/"panel_D_all.parquet",columns=[*BOX,"problem","T","vol12","hist36","days_to_next"])
V=P[(P["T"]>=AS)&(P["T"]<=VAL_END_MI)].drop_duplicates([*BOX,"T"]).copy(); V["problem"]=""
rec=pd.read_parquet(PRED/"recalls.parquet"); rb=pd.read_parquet(PRED/"recall_boxes.parquet").merge(rec[["res_event_number","day_init","day_public"]],on="res_event_number")
# oracle: devices whose next recall starts within 12 months, the soonest first (it knows the future)
V["oracle"]=np.where(V.days_to_next<=365, 1000-V.days_to_next, -1)
# a 'patient' oracle: alarm as EARLY as possible within the 12-month window (maximises lead)
V["oracle_early"]=np.where(V.days_to_next<=365, V.days_to_next, -1)
evm=rb[(rb.day_init>=mi_to_day(VAL_START_MI))&(rb.day_init<=END)]
print("validation recalls", evm.res_event_number.nunique(), "| on distinct devices", evm[BOX].drop_duplicates().shape[0], "| months of recalls 36 -> per month", round(evm.res_event_number.nunique()/36,1))
for k in (5,20,100):
    for sc in ("oracle","oracle_early"):
        a=top_k_new(V,sc,k,cooldown_months=12,unit="device"); cov=event_coverage(a,rb,mi_to_day(VAL_START_MI),END,max_lead_days=365)
        print(f"k={k:3d} {sc:13s} caught {cov.caught.mean():.1%}  precision {alarm_precision(a,365,END):.1%}  median lead {summary(cov)['lead_median_days']:.0f} d")
