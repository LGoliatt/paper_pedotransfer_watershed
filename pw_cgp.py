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

import matplotlib.pyplot as pl
import numpy as np
import scipy.constants
from docopt import docopt

import cgp


np.float  = float    
np.int    = int   #module 'numpy' has no attribute 'int'
np.object = object    #module 'numpy' has no attribute 'object'
np.bool   = bool    #module 'numpy' has no attribute 'bool'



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
basename='cgp_'
pd.options.display.float_format = '{:.3f}'.format

from read_data_tds import *

test_size=0.3

for run in range(run0, n_runs):
    random_seed=run+37
    datasets = [
                read_tds_fishpond(dataset='TDS', target='tds', test_size=test_size, seed=random_seed),        
               ]

    
    def objective(individual, seed, 
                  X_train, y_train,):
        """Objective function of the regression task.
    
        Parameters
        ----------
        individual : Individual
            Individual of the Cartesian Genetic Programming Framework.
        target_function : Callable
            Target function.
    
        Returns
        -------
        Individual
            Modified individual with updated fitness value.
        """
        #if not individual.fitness_is_None():
            #return individual
    
        n_function_evaluations = X_train.shape[0]
        np.random.seed(seed)
        f_graph = individual.to_func()
        y = np.empty(n_function_evaluations)
        #x = np.random.uniform(-4, 4, size=(n_function_evaluations, 2))
        #for i, x_i in enumerate(X_train):
        for i in range(n_function_evaluations):
            with warnings.catch_warnings():  # ignore warnings due to zero division
                warnings.filterwarnings(
                    "ignore", message="divide by zero encountered in double_scalars"
                )
                warnings.filterwarnings(
                    "ignore", message="invalid value encountered in double_scalars"
                )
                try:
                    #print('>>',x_i.reshape(-1,1))
                    #y[i] = f_graph(x_i.reshape(-1,1))[0]
                    y[i] = f_graph(*X_train[i])#[0]
                except ZeroDivisionError:
                    individual.fitness = -np.inf
                    return individual
    
        #loss = np.mean(((y_train - y)*y_train/y_train.mean()) ** 2)
        loss = np.mean(((y_train - y)) ** 2)**0.5
        individual.fitness = -loss
    
        return individual
        
    #%% 
    
    pd.options.display.float_format = '{:.3f}'.format
    for run in range(run0, n_runs):
        random_seed=run+10
        
        for dataset in datasets:#[:1]:
            dr=dataset['name'].replace(' ','_').replace("'","").lower()
            path='./pkl_'+dr+'/'
            os.system('mkdir  -p '+path)
            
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
                #feature_names = [i.replace('_{-0}', '') for i in feature_names]
                samples = str(n_samples_train) + '-' + str(n_samples_test)
                np.random.seed(random_seed)
                
                population_params = {"n_parents": 2, "seed": random_seed}
    
                genome_params = {
                    "n_inputs": X_train.shape[1],
                    "n_outputs": 1,
                    "n_columns": 50,
                    "n_rows": 1,
                    "levels_back": 5,
                    "primitives": (cgp.Add, cgp.Sub, cgp.Mul, cgp.ConstantFloat, cgp.Div),# cgp.Pow, cgp.IfElse),
                }
            
                ea_params = {"n_offsprings": 1000, "tournament_size": 2, "n_processes": 6, "mutation_rate": 0.30,}
                
                evolve_params = {"max_generations": 100, "min_fitness": 0.0}        
                # create population that will be evolved
                pop = cgp.Population(**population_params, genome_params=genome_params)        
                # create instance of evolutionary algorithm
                ea = cgp.ea.MuPlusLambda(**ea_params)       
                # define callback for recording of fitness over generations
                history = {}
                history["fitness_parents"] = []
            
                def recording_callback(pop):
                    history["fitness_parents"].append(pop.fitness_parents())    
                    
                # the objective passed to evolve should only accept one argument,
                # the individual
                obj = functools.partial(objective, seed=population_params["seed"],
                                        X_train=X_train, y_train=y_train,)
                # Perform the evolution
                cgp.evolve(pop, obj, ea, **evolve_params, print_progress=True, callback=recording_callback)
                champion = pop.champion
                f_graph = champion.to_func()
                print(champion.to_sympy())
                #%%
                from hydroeval import  kge
                y_pred = np.array([f_graph(*x) for x in X_test])
                rmse, r2 = mean_squared_error(y_test, y_pred)**.5, r2_score(y_test, y_pred)
                cor=r=pearsonr(y_test.ravel(), y_pred.ravel())[0] 
                kge_value=kge_=kge(y_test.ravel(), y_pred.ravel())[0][0]
                print(rmse, r2,r)

                fig = pl.figure(figsize=[8,4])
                #pl.plot(y_test, 'r.-', y_pred,'b.-')
                pl.plot(y_test, 'r-', y_pred,'b-')
                pl.title(dataset_name+'\n'+'RMSE = '+str(rmse)+'\n'+'R$^2$ = '+str(r2)+'\n'+'KGE = '+str(kge_))
                pl.show()
                #
                fig = pl.figure(figsize=[8,8])
                pl.plot(y_test,y_test, 'r-', y_test,y_pred,'bo')
                pl.title(dataset_name+'\n'+'RMSE = '+str(rmse)+'\n'+'R$^2$ = '+str(r2)+'\n'+'R = '+str(r))
                pl.show()
    
                fig = pl.figure(figsize=[10, 4])
                pl.plot(y_test, 'r-o', label='Observed')
                pl.plot(y_pred, 'b-.o', label='Predicted', ms=4)
                pl.legend()
                pl.title(dataset_name + ' - ' + samples + ' - ' + ' ' +
                         'RMSE = ' + str("%.3f"%rmse) + ' ' +
                         'R2 = ' + str("%.3f"%r2) + ' ' +
                         'Correlation = ' + str("%.3f"%cor) + ' ' +
                         #'NSE = ' + str("%.3f"%nse_value) + ' ' +
                         'KGE = ' + str("%.3f"%kge_value)+ '\n' +
                         '$' + str(champion.to_sympy())+'$' 
                         )
                pl.show()
        
                pl.savefig('./figures/' + dataset_name + basename + task + '-' + samples + '.png')
        
                pl.clf()
                pl.close()
    
    #%%
