#!/usr/bin/env python3
"""Post-recall reporting echo: Does reporting for a recalled device surge AFTER the recall is initiated?
For every 2013+ recall event with an exact device key (GTIN or K/PMA number), count
matched reports per month from -24 to +24 months around event_date_initiated, and
compare with the same-category baseline (all reports in the event's product codes).
Only events initiated <= 2024-06 so that +24 months lies inside the frozen corpus.
"""
import glob, gzip, json, sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rules import IDX, LINK
from datetime import date

K = json.load(gzip.open(LINK / 'event_keys.json.gz', 'rt'))
END = date(2024, 6, 30).toordinal()
E = {ev: e for ev, e in K.items() if e['init'] <= END and (e['gtins'] or e['ks'])}
print('events with exact key and full +24m follow-up:', len(E))
udi = pd.DataFrame([(g, ev) for ev, e in E.items() for g in e['gtins']], columns=['udi', 'ev']).drop_duplicates()
pma = pd.DataFrame([(k, ev) for ev, e in E.items() for k in e['ks']], columns=['pma_pmn', 'ev']).drop_duplicates()
code = pd.DataFrame([(c, ev) for ev, e in E.items() for c in e['codes']], columns=['product_code', 'ev']).drop_duplicates()
init = pd.Series({ev: e['init'] for ev, e in E.items()}, name='init')
cls = pd.Series({ev: e['class'] for ev, e in E.items()}, name='cls')

def rel_month(m):
    m = m.join(init, on='ev')
    m['rel'] = np.floor((m.day - m.init) / 30.44).astype(int)
    return m[(m.rel >= -24) & (m.rel < 24)].groupby(['ev', 'rel']).size()

dev_parts, cat_parts = [], []
for i, f in enumerate(sorted(glob.glob(str(IDX / '*.csv.gz')))):
    sh = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=['mdr_report_key', 'date_received', 'product_code', 'pma_pmn', 'udi'])
    sh['day'] = pd.to_datetime(sh.date_received, format='%Y%m%d', errors='coerce').map(lambda d: d.toordinal() if pd.notna(d) else -1)
    sh = sh[sh.day > 0]
    d = pd.concat([sh.merge(udi, on='udi'), sh.merge(pma, on='pma_pmn')]).drop_duplicates(['mdr_report_key', 'ev'])
    dev_parts.append(rel_month(d[['ev', 'day']]))
    cat_parts.append(rel_month(sh.merge(code, on='product_code')[['ev', 'day']]))
    if i % 40 == 0: print(f'  [{i+1}/268]', flush=True)

dev = pd.concat(dev_parts).groupby(level=[0, 1]).sum().unstack(fill_value=0).reindex(columns=range(-24, 24), fill_value=0)
cat = pd.concat(cat_parts).groupby(level=[0, 1]).sum().unstack(fill_value=0).reindex(columns=range(-24, 24), fill_value=0)
dev = dev[dev.sum(axis=1) >= 20]           # events with enough device-level reports to compare
cat = cat.reindex(dev.index)
print('events with >=20 device-level reports in the 48-month span:', len(dev))

def block(frame, lo, hi): return frame.loc[:, lo:hi - 1].sum(axis=1)
pre12, post12 = block(dev, -12, 0), block(dev, 0, 12)
pre_c, post_c = block(cat, -12, 0), block(cat, 0, 12)
ratio = (post12 + 1) / (pre12 + 1)
ratio_c = (post_c + 1) / (pre_c + 1)
out = {
    'n_events': int(len(dev)),
    'device_reports_12m_after_vs_before': {'median_ratio': round(float(ratio.median()), 2), 'p25': round(float(ratio.quantile(.25)), 2), 'p75': round(float(ratio.quantile(.75)), 2),
                                           'share_events_ratio_gt_2': round(float((ratio > 2).mean()), 3), 'share_events_ratio_gt_5': round(float((ratio > 5).mean()), 3),
                                           'share_events_ratio_lt_0_5': round(float((ratio < .5).mean()), 3)},
    'category_baseline_12m_after_vs_before': {'median_ratio': round(float(ratio_c.median()), 2), 'share_gt_2': round(float((ratio_c > 2).mean()), 3)},
    'pooled_device_reports_by_relative_month': {str(m): int(v) for m, v in dev.sum().items()},
    'median_normalised_profile': {},
    'by_class_median_ratio': {c: round(float(ratio[cls.reindex(dev.index) == c].median()), 2) for c in ['Class I', 'Class II', 'Class III']},
    'share_of_48m_device_reports_arriving_after_initiation': round(float(block(dev, 0, 24).sum() / dev.sum().sum()), 3),
}
# per-event normalised monthly profile (each event's months divided by its own pre-12m mean), median across events
norm = dev.div(dev.loc[:, -12:-1].mean(axis=1).replace(0, np.nan), axis=0)
out['median_normalised_profile'] = {str(m): round(float(v), 2) for m, v in norm.median().items()}
# peak month after initiation
post_peak = dev.loc[:, 0:23].idxmax(axis=1)
out['post_initiation_peak_month_distribution'] = {str(k): int(v) for k, v in post_peak.value_counts().sort_index().items()}
json.dump(out, open(LINK / 'post_recall_reporting.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
