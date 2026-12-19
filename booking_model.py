import pandas as pd, numpy as np, matplotlib, matplotlib.ticker
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import roc_auc_score, classification_report, average_precision_score
df=pd.read_csv('data.csv',encoding='ISO-8859-1')
df['flight_day']=df.flight_day.map({'Mon':1,'Tue':2,'Wed':3,'Thu':4,'Fri':5,'Sat':6,'Sun':7})
df['extras_count']=df[['wants_extra_baggage','wants_preferred_seat','wants_in_flight_meals']].sum(axis=1)
df['stay_per_pax']=df.length_of_stay/df.num_passengers
df['is_weekend_flight']=df.flight_day.isin([6,7]).astype(int)
df['log_purchase_lead']=np.log1p(df.purchase_lead)
df['short_notice']=(df.purchase_lead<=7).astype(int)
top=df.booking_origin.value_counts().head(10).index
df['origin_grp']=df.booking_origin.where(df.booking_origin.isin(top),'Other')
df['route_origin']=df.route.str[:3]; df['route_dest']=df.route.str[3:]
dest_top=df.route_dest.value_counts().head(8).index
df['dest_grp']=df.route_dest.where(df.route_dest.isin(dest_top),'Other')
X=pd.get_dummies(df.drop(columns=['booking_complete','booking_origin','route','route_origin','route_dest','purchase_lead']),columns=['sales_channel','trip_type','origin_grp','dest_grp'],dtype=int)
y=df.booking_complete
rf=RandomForestClassifier(n_estimators=300,min_samples_leaf=3,class_weight='balanced_subsample',n_jobs=-1,random_state=42)
cv=StratifiedKFold(5,shuffle=True,random_state=42)
res=cross_validate(rf,X,y,cv=cv,scoring=['roc_auc','accuracy','precision','recall','f1','average_precision'],n_jobs=1)
for k in res:
    if k.startswith('test'): print(k,round(res[k].mean(),3),round(res[k].std(),3))
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
rf.fit(Xtr,ytr); p=rf.predict_proba(Xte)[:,1]
print('holdout AUC',roc_auc_score(yte,p),'AP',average_precision_score(yte,p))
print(classification_report(yte,rf.predict(Xte)))
rf.fit(X,y)
imp=pd.Series(rf.feature_importances_,X.columns).sort_values(ascending=False)
print(imp.head(15).round(3))
imp.to_csv('importances.csv')
top=imp.head(12)[::-1]
pretty={'log_purchase_lead':'Purchase lead time (log days)','length_of_stay':'Length of stay','stay_per_pax':'Stay per passenger','flight_hour':'Flight hour','flight_day':'Flight day','flight_duration':'Flight duration','num_passengers':'Passengers','extras_count':'Extras requested (count)','wants_extra_baggage':'Wants extra baggage','wants_in_flight_meals':'Wants in-flight meals','wants_preferred_seat':'Wants preferred seat','origin_grp_Australia':'Origin: Australia','origin_grp_Other':'Origin: other countries','is_weekend_flight':'Weekend flight','sales_channel_Mobile':'Sales channel: mobile','sales_channel_Internet':'Sales channel: internet','dest_grp_Other':'Route destination: other','short_notice':'Booked ≤7 days ahead'}
labels=[pretty.get(i, i.replace('origin_grp_','Origin: ').replace('dest_grp_','Destination: ')) for i in top.index]
fig,ax=plt.subplots(figsize=(5.6,4.6),dpi=200)
cols=['#C8102E' if i>=len(top)-3 else '#7A8CA5' for i in range(len(top))]
ax.barh(labels,top.values,color=cols)
for i,v in enumerate(top.values): ax.text(v+.002,i,f'{v:.1%}',va='center',fontsize=8,color='#333')
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0,decimals=0)); ax.set_xlabel('Share of model importance',fontsize=8); ax.tick_params(labelsize=8)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.set_xlim(0,top.max()*1.18); plt.tight_layout(); plt.savefig('imp.png',transparent=False,facecolor='white')
