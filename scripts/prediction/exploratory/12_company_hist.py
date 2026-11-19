"""EXPLORATORY: company-level recall history (recalls of the same company in OTHER product codes, public before T)
as alarm score and as GB feature; universe = all device boxes (panel_D_all); evaluation as 06_baselines."""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0,"scripts/prediction")
from pred_eval import alarm_precision, event_coverage, summary, top_k_new
from pred_rules import PRED, VAL_START_MI, VAL_END_MI, mi_to_day, day_to_mi
from replay import label_known_at
BOX=["firm_key","product_code"]; AS=VAL_START_MI-12; END=mi_to_day(VAL_END_MI+1)-1
rec=pd.read_parquet(PRED/"recalls.parquet"); rb=pd.read_parquet(PRED/"recall_boxes.parquet").merge(rec[["res_event_number","day_init","day_public"]],on="res_event_number")
sc=pd.read_parquet(PRED/"site_company.parquet").set_index("site_key").company_key
# company of every recall: its mapped boxes' company, else the company of its FEI site (covers recalls without a box)
comp=rb[["res_event_number","firm_key"]].drop_duplicates()
fe=rec[["res_event_number","fei"]].assign(firm_key=lambda d: ("F:"+d.fei.astype(str).str.strip().str.lstrip("0")).map(sc))
comp=pd.concat([comp,fe[fe.firm_key.notna()][["res_event_number","firm_key"]]]).drop_duplicates()
cr=comp.merge(rec[["res_event_number","day_public"]],on="res_event_number"); cr["pmi"]=cr.day_public.map(day_to_mi)
own=rb[["res_event_number",*BOX]].drop_duplicates()
P=pd.read_parquet(PRED/"panel_D_all.parquet")
def comp_feats(D):
    t=D[[*BOX,"T"]].drop_duplicates()
    for w in (12,36):
        cc=pd.concat([cr.assign(T=cr.pmi+s) for s in range(1,w+1)])[["firm_key","T","res_event_number"]]
        tot=cc.groupby(["firm_key","T"]).res_event_number.nunique().rename("c").reset_index()
        oc=pd.concat([own.merge(cr[["res_event_number","pmi"]],on="res_event_number").assign(T=lambda d,s=s: d.pmi+s) for s in range(1,w+1)])
        o=oc.groupby([*BOX,"T"]).res_event_number.nunique().rename("o").reset_index()
        t=t.merge(tot,on=["firm_key","T"],how="left").merge(o,on=[*BOX,"T"],how="left")
        t[f"comp_other{w}"]=(t.c.fillna(0)-t.o.fillna(0)).clip(lower=0); t=t.drop(columns=["c","o"])
    return D.merge(t,on=[*BOX,"T"],how="left")
FEATS=["p3","p6","p12","growth","new_code","prr","vol12","death12","injury12","hist36","hist60","months_since_recall"]
tr=comp_feats(P[(P["T"]>=2013*12)&(P["T"]+12<=AS)])
y=label_known_at(tr,rb,cutoff_day=mi_to_day(AS),horizon_days=365)
V=comp_feats(P[(P["T"]>=AS)&(P["T"]<=VAL_END_MI)].copy())
gb=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,random_state=0).fit(tr[FEATS],y)
gb2=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,random_state=0).fit(tr[FEATS+["comp_other12","comp_other36"]],y)
V["gb"]=gb.predict_proba(V[FEATS])[:,1]; V["gb_comp"]=gb2.predict_proba(V[FEATS+["comp_other12","comp_other36"]])[:,1]
V["comp36"]=V.comp_other36+V.vol12/1e7; V["random"]=np.random.default_rng(0).random(len(V))
V["comp36_nohist"]=np.where(V.hist36==0,V.comp36,-1)
h=rb.merge(rb[[*BOX,"res_event_number","day_public"]],on=BOX,suffixes=("","_o"))
h=h[(h.res_event_number_o!=h.res_event_number)&(h.day_public_o<h.day_init)&(h.day_public_o>=h.day_init-1096)]
WH=set(h.res_event_number)
scores={"random":"random","recall in the last 36 months":"hist36","count-only GB":"gb","company recalls other codes 36m":"comp36",
        "company recalls, devices without own history":"comp36_nohist","GB + company history":"gb_comp"}
rows=[]
for k in (5,20,100):
    for nm,c in scores.items():
        a=top_k_new(V,c,k,cooldown_months=12,unit="device"); prec=alarm_precision(a,365,END)
        cov=event_coverage(a,rb,mi_to_day(VAL_START_MI),END,max_lead_days=365)
        for sp,cc in (("all",cov),("no recall history",cov[~cov.res_event_number.isin(WH)]),("with recall history",cov[cov.res_event_number.isin(WH)])):
            rows.append({"k":k,"score":nm,"split":sp,"precision":prec,**summary(cc)})
R=pd.DataFrame(rows); pd.set_option("display.width",220)
print(R.pivot_table(index="score",columns=["split","k"],values="caught_share").round(3).to_string())
print(R[R.split=="all"].pivot_table(index="score",columns="k",values="precision").round(3).to_string())
R.to_csv("/Users/antonschedel/Documents/projects/thesis/data/prediction/exploratory/company_hist_eval.csv",index=False)
