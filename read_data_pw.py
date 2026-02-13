# -*- coding: utf-8 -*
import numpy as np
import pandas as pd
import seaborn as sns
import pylab as pl    
from sklearn.model_selection import train_test_split
np.bool = np.bool_

pl.rc('text', usetex=True)
pl.rc('font',**{'family':'serif','serif':['Palatino']})
    
#%%
def read_pw(dataset=None, target=None, test_size=None, seed=None):
    #%% 
    fn='./data/bancodedados.csv'
    X = pd.read_csv(fn, header=0)
    X.drop([
        'Obs', 'X', 'Y', 'Cultura',   'PSI','Classe Textural',
               ]
        , axis=1, inplace=True)
        
    for c in X.columns:#.drop('UCS'):
        X[c] = X[c].astype(float)


    target_names=['Ksat', ]
    
    variable_names=list(X.columns.drop(target_names))
    #variable_names=['ec', 'temp-air', 'pH', 'volt-turbidity', 'temp-ext', 'hum-ext', 'heat-index-ext',]
    X=X[variable_names+target_names]
    X.dropna(inplace=True)
       
    categorical_columns=[]   
    for cc in categorical_columns:
        #print(cc)       
        le = LabelEncoder(); 
        le.fit(X[cc].values.ravel()); 
        X[cc] = le.transform(X[cc].values.ravel()).reshape(-1,1)
        #classes = dict(zip(le.transform(le.classes_), le.classes_))
        
    if test_size==0 or test_size==None:    
        X_train, y_train = X[variable_names].values, X[target_names].values
        X_test , y_test  = pd.DataFrame([[],]).values, pd.DataFrame([[],]).values
    else:
        X_train, X_test, y_train, y_test = train_test_split(X[variable_names].values, X[target_names].values, test_size=test_size, shuffle=True, random_state=seed)
        y_train, y_test = y_train.ravel(), y_test.ravel()

    
    df = X[variable_names+target_names].copy()
    df.columns = ['$x_'+str(i+1)+'$' for i in range(len(variable_names))]+['$y$'] # [x.replace('(wt%)','') for x in df.columns]

    #pl.figure(figsize=(5, 4))
    #corr = df.corr().round(2)
    #mask = np.triu(np.ones_like(corr, dtype=np.bool))
    #heatmap = sns.heatmap(corr, mask=mask, vmin=-1, vmax=1, annot=True, cmap='BrBG',)
    ##heatmap = sns.heatmap(corr, mask=None, vmin=-1, vmax=1, annot=True, cmap='BrBG',)
    #heatmap.set_title(dataset+': Correlation Heatmap ', fontdict={'fontsize':12}, pad=12);
    #pl.savefig(dataset+'_heatmap_correlation'+'.png',  bbox_inches='tight', dpi=300)
    #pl.show()
    
    n=len(y_train);     
    n_samples, n_features = X_train.shape 

    df_train=pd.DataFrame(X_train, columns=variable_names); df_train[target_names]=y_train.reshape(-1,1)
    stat_train = df_train.describe().T
    #print(stat_train.to_latex(),)
    stat_train.to_latex(buf=(dataset+'_train'+'.tex').lower(), float_format="%.2f", index=True, caption='Basic statistics for dataset '+dataset+'.')

    
    task = 'regression' #if target_names[0]=='UCS' else 'classification'
    regression_data =  {
      'task'            : task,
      'name'            : dataset, 
      'feature_names'   : np.array(variable_names),
      'target_names'    : target_names,
      'n_samples'       : n_samples, 
      'n_features'      : n_features,
      'X_train'         : X_train,
      'y_train'         : y_train.reshape(1,-1),
      'X_test'          : X_test,
      'y_test'          : y_test.reshape(1,-1),
      'targets'         : target_names,
       #'true_labels'     : classes,
      'predicted_labels': None,
      'descriptions'    : 'None',
      'reference'       : "https://data.mendeley.com/datasets/w5gnr5wk7f/2",
      'items'           : None,
      'normalize'       : None,
      }
    #%%
    return regression_data
   
if __name__ == "__main__": 
    
    test_size, seed= 0.3, 0
    ds_names=[]
    ds_names+=['HC',]
    for d in ds_names:
        dataset=d
        D=read_pw(dataset=dataset, target='Ksat', test_size=test_size, seed=seed)
        print(D['name'], D['n_samples'])
        print(D['feature_names'])
    
