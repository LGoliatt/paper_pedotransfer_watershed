#!/usr/bin/python
# -*- coding: utf-8 -*-    
import numpy as np
import pandas as pd
import os
import sys, getopt
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr

import sys
if not sys.warnoptions:
    import warnings
    warnings.simplefilter("ignore")
    

import functools
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pylab as pl

import tengp

np.int = np.int64
np.float = np.float64
np.bool = np.bool_
#%%

program_name = sys.argv[0]
arguments = sys.argv[1:]
count = len(arguments)

#print ("This is the name of the script: ", program_name)
#print ("Number of arguments: ", len(arguments))
#print ("The arguments are: " , arguments)

if len(arguments)>0:
    if arguments[0]=='-r':
        run0 = int(arguments[1])
        n_runs = run0+1
else:
    run0, n_runs = 0, 1


#%%
basename='tengp_'

run0, n_runs=0,1

pd.options.display.float_format = '{:.3f}'.format

from read_data_tds import *

test_size=0.3

for run in range(run0, n_runs):
    random_seed=run+37
    datasets = [
                read_tds_fishpond(dataset='TDS', target='tds', test_size=test_size, seed=random_seed),        
               ]
    
    pd.options.display.float_format = '{:.3f}'.format
    for run in range(run0, n_runs):
        random_seed=run+10
        
        for dataset in datasets:#[:1]:
            dr=dataset['name'].replace(' ','_').replace("'","").lower()
            path='./pkl_tengp_'+dr+'/'
            os.system('mkdir -p '+path)
            
            #for (target,y_train,y_test) in zip(dataset['target_names'], dataset['y_train'], dataset['y_test']):                        
            for tk, tn in enumerate(dataset['target_names']):
                print (tk, tn)
                target                          = dataset['target_names'][tk]
                y_train_, y_test_               = dataset['y_train'][tk], dataset['y_test'][tk]
                dataset_name, X_train, X_test   = dataset['name'], dataset['X_train'], dataset['X_test']
                n_samples_train, n_features     = dataset['n_samples'], dataset['n_features']
                task, normalize                 = dataset['task'], dataset['normalize']
                y_train                         = y_train_
                y_test                          = y_test_
                n_samples_test                  = len(y_test)
                np.random.seed(random_seed)
    
                s=''+'\n'
                s+='='*80+'\n'
                s+='Dataset                    : '+dataset_name+' -- '+target+'\n'
                s+='Number of training samples : '+str(n_samples_train) +'\n'
                s+='Number of testing  samples : '+str(n_samples_test) +'\n'
                s+='Number of features         : '+str(n_features)+'\n'
                s+='Normalization              : '+str(normalize)+'\n'
                s+='Task                       : '+str(dataset['task'])+'\n'
                s+='Reference                  : '+str(dataset['reference'])+'\n'
                s+='='*80
                s+='\n'            
                
                print(s)
                feature_names=dataset['feature_names']
                target_name=dataset['targets'][0]
                #feature_names = [i.replace('_{-0}', '') for i in feature_names]
                np.random.seed(random_seed)
                                
                def protected_division(x, y):
                    return np.divide(x, y, out=np.copy(x), where=y!=0)
                def pow3(x1):
                    return x1**3
                def pow4(x1):
                    return x1**4
                
                funset = tengp.FunctionSet()
                funset.add(np.add, 2)
                funset.add(np.subtract, 2)
                funset.add(np.multiply, 2)
                funset.add(np.divide, 2)
                #funset.add(protected_division, 2)
                funset.add(np.sin, 1)
                funset.add(np.cos, 1)
                funset.add(pow3, 1)
                funset.add(pow4, 1)
                #funset.add(np.log, 1)
                #funset.add(np.sinh, 1)
                #funset.add(np.tanh, 1)
                
                params = tengp.Parameters(n_inputs=X_train.shape[1],
                                          n_outputs=1,
                                          n_columns=10,
                                          n_rows=4,
                                          function_set=funset)   

                # cost function
                from sklearn.metrics import mean_squared_error
                
                # run evolution
                res = tengp.simple_es(X_train,
                                      y_train,
                                      mean_squared_error,
                                      params,
                                      random_state=random_seed,
                                      mutation='probabilistic',
                                      population_size=500,
                                      mutation_probability=0.10,
                                      evaluations=150000,                                     
                                      verbose=100)
                
                # import sympy as sp
                # [sp.var('x'+str(i), real=True) for i in range(n_features)]
                # e=res[0].get_expression()[0]
                # from numpy import add, multiply, subtract, sin, cos, tan, sinh, cosh, tanh, log, log10
                # f = eval(e)
                # f=sp.sympify(f)
                # f=sp.Array(f)
                # with open('function.py', 'w') as fn:
                #     fn.write('g='+e)
                    
                # exec(open("function.py").read())
                
                # x=['x'+str(i) for i in range(n_features)]
                
                # g=sp.lambdify(x,g)
                # # print fitness and phenotype of best individual
                # print(res[0].fitness, f)
                # #print(res[0].get_expression())   
                    
                import sympy as sp; sp.init_printing()
                x=['x'+str(i) for i in range(n_features)]
               
                e=res[0].get_expression()[0]
                converter = {
                        'subtract'   : lambda x, y : x - y,
                        'protected_division'   : lambda x, y : x/y,
                        'div'   : lambda x, y : x/y,
                        'divide'   : lambda x, y : x/y,
                        'multiply'   : lambda x, y : x*y,
                        'add'   : lambda x, y : x + y,
                        'neg'   : lambda x    : -x,
                        'power' : lambda x, y : x**y,
                        'sin'   : lambda x    : sp.sin(x),
                        'cos'   : lambda x    : sp.cos(x),
                        'tan'   : lambda x    : sp.tan(x),
                        'dtanh' : lambda x    : sp.tanh(x),
                        'log'   : lambda x    : sp.log(x),
                        'inv'   : lambda x    : 1/x,
                        'sqrt'  : lambda x    : x**0.5,
                        'pow3'  : lambda x    : x**3,
                        'pow4'  : lambda x    : x**4,
                    }
                              
             
                next_e = sp.sympify((e), locals=converter)
                print(next_e)
                g=sp.lambdify(x,next_e)
                #%%
                from hydroeval import  kge
                s = [ {'x'+str(i):x[i] for i in range(len(x))} for x in X_test]
                #y_pred = np.array([ f.subs({'x'+str(i):x[i] for i in range(len(x))}) for x in X_test])
                y_pred = np.array([ g(**s[i]) for i in range(n_samples_test)])
                rmse, r2 = mean_squared_error(y_test, y_pred)**.5, r2_score(y_test, y_pred)
                r=pearsonr(y_test.ravel(), y_pred.ravel())[0] 
                kge_=kge(y_test.ravel(), y_pred.ravel())[0][0]
                print(rmse, r2,r)
                            
                fig = pl.figure(figsize=[8,4])
                #pl.plot(y_test, 'r.-', y_pred,'b.-')
                pl.plot(y_test, 'r-', y_pred,'b-')
                pl.title(dataset_name+' - '+target_name+'\n'+'RMSE = '+str(rmse)+'\n'+'R$^2$ = '+str(r2)+'\n'+'KGE = '+str(kge_))
                pl.show()
                #
                fig = pl.figure(figsize=[5,5])
                pl.plot(y_test,y_test, 'r-', y_test,y_pred,'bo')
                pl.title(dataset_name+' - '+target_name+'\n'+'RMSE = '+str(rmse)+'\n'+'R$^2$ = '+str(r2)+'\n'+'R = '+str(r))
                pl.show()
    
    
    #%%
