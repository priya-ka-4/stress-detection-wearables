import sys,numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import chi2_contingency, kruskal
df=pd.read_csv(sys.argv[1])
print(df.isna().sum().to_dict()); print(df['Stress Level'].value_counts())
y=(df['Stress Level']=='High').astype(int)
df['ex']=df['Exercise Level'].map({'Low':0,'Moderate':1,'High':2})
base=['Sleep Hours','ex','Work Hours per Week','Screen Time per Day (Hours)','Age']
full=pd.get_dummies(df.drop(columns=['Stress Level','Exercise Level']),drop_first=True).astype(float)
for c in base:
  print(c, 'kruskal p=%.3f'%kruskal(*[g[c].values for _,g in df.groupby('Stress Level')]).pvalue)
for c in ['Country','Gender','Diet Type','Mental Health Condition','Exercise Level']:
  print(c,'chi2 p=%.3f'%chi2_contingency(pd.crosstab(df[c],df['Stress Level']))[1])
cv=StratifiedKFold(5,shuffle=True,random_state=0)
models={'majority':DummyClassifier(),'DT d5':DecisionTreeClassifier(max_depth=5,random_state=0),'KNN5':make_pipeline(StandardScaler(),KNeighborsClassifier(5)),
'LogReg':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),'RF':RandomForestClassifier(300,random_state=0,n_jobs=-1),'HGB':HistGradientBoostingClassifier(random_state=0)}
for nm,X in [('5 features',df[base]),('all features',full)]:
  print('==',nm)
  for k,m in models.items():
    a=cross_val_score(m,X,y,cv=cv,scoring='accuracy').mean(); r=cross_val_score(m,X,y,cv=cv,scoring='roc_auc').mean()
    print(f'{k:9s} acc={a:.3f} auc={r:.3f}')
  s,_,p=permutation_test_score(LogisticRegression(max_iter=1000),StandardScaler().fit_transform(X),y,cv=cv,scoring='roc_auc',n_permutations=200,random_state=0)
  print('perm test LR auc',round(s,3),'p',round(p,3))
# 3-class too
y3=df['Stress Level']
print('3-class RF acc',cross_val_score(RandomForestClassifier(300,random_state=0),full,y3,cv=cv).mean(),'majority',y3.value_counts(normalize=True).max())
