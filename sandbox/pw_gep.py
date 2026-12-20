#!/usr/bin/python
# -*- coding: utf-8 -*-    
import numpy as np
import pandas as pd
import os
import sys, getopt
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr

import geppy as gep
from deap import creator, base, tools
import random

import operator 
import math
import datetime

import sys

if not sys.warnoptions:
    import warnings
    warnings.simplefilter("ignore")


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
    run0, n_runs = 0, 10



#%%
basename='evo_ml_'


def protected_div(x1, x2):
    if abs(x2) < 1e-6:
        return 1
    return x1 / x2

def protected_sqrt(x1):
    return math.sqrt(abs(x1))

def if_then_else(input, output1, output2):
    return output1 if input else output2

def protected_pow(x1,x2):
    return math.pow(abs(x1),x2)

def protected_tanh(x1,x2):
    return math.tanh(x1*x2)

def protected_sin(x1,x2):
    return math.sin(x1*x2)


pd.options.display.float_format = '{:.3f}'.format

run0, n_runs=0,10

pd.options.display.float_format = '{:.3f}'.format
from read_data_tds import *

test_size=0.3

for run in range(run0, n_runs):
    random_seed=run+37
    datasets = [
                read_tds_fishpond(dataset='TDS', target='tds', test_size=test_size, seed=random_seed),        
               ]

   
    for dataset in datasets:#[:1]:
        dr=dataset['name'].replace(' ','_').replace("'","").lower()
        path='./pkl_'+dr+'/'
        os.system('mkdir  '+path)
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
            feature_names=[i.replace('-','') for i in dataset['feature_names']]
            feature_names = [i.replace('{', '').replace('}', '') for i in feature_names]
            feature_names = [i.replace('(', '').replace(')', '') for i in feature_names]
            feature_names = [i.replace(' ', '').replace('_', '') for i in feature_names]
            feature_names = [i.replace('%', '').replace('/', '') for i in feature_names]
            #feature_names = [f.split(' ')[0] for f in feature_names]
            feature_names = ['x'+str(i+1) for i in range(len(feature_names))]
            np.random.seed(random_seed)

            pset = gep.PrimitiveSet('Main', input_names=feature_names)
            pset.add_function(operator.add, 2)
            pset.add_function(operator.sub, 2)
            pset.add_function(operator.mul, 2)
            pset.add_function(operator.abs, 1)
            pset.add_function(operator.neg, 1)
            #pset.add_function(operator.pow, 2)
            pset.add_function(protected_div, 2)
            #pset.add_function(protected_tanh, 2)
            #pset.add_function(protected_sin, 2)
            #pset.add_function(protected_pow,2)
            #pset.add_function(protected_sqrt, 1)
            #pset.add_function(powe, 2)
            
            pset.add_function(math.sin, 1)        
            pset.add_function(math.cos, 1)
            #pset.add_function(math.exp, 1)
            pset.add_function(math.tan, 1)
            #pset.add_function(math.tanh, 1)
            #pset.add_function(if_then_else, 3)
            pset.add_rnc_terminal()

            from deap import creator, base, tools
            creator.create("FitnessMin", base.Fitness, weights=(-1,))  # to minimize the objective (fitness)
            creator.create("Individual", gep.Chromosome, fitness=creator.FitnessMin)

            h = 7             # head length
            n_genes = 2       # number of genes in a chromosome
            r = 7            # length of the RNC array
            enable_ls = False  # whether to apply the linear scaling technique

            toolbox = gep.Toolbox()
            toolbox.register('rnc_gen', random.randint, a=-50, b=50)   # each RNC is random integer within [-5, 5]
            toolbox.register('gene_gen', gep.GeneDc, pset=pset, head_length=h, rnc_gen=toolbox.rnc_gen, rnc_array_length=r)
            toolbox.register('individual', creator.Individual, gene_gen=toolbox.gene_gen, n_genes=n_genes, linker=operator.add)
            toolbox.register("population", tools.initRepeat, list, toolbox.individual)            
            # compile utility: which translates an individual into an executable function (Lambda)
            toolbox.register('compile', gep.compile_, pset=pset)
            
    
            
            def evaluate(individual):
                """Evalute the fitness of an individual: MAE (mean absolute error)"""
                func = toolbox.compile(individual)                
                # below call the individual as a function over the inputs                
                Yp = np.array(list(map(func, *X_train.T)))
                # Yp = np.array(list(map(func, AT, V, AP, RH)))                 
                # return the MSE as we are evaluating on it anyway - then the stats are more fun to watch...
                return np.mean((y_train - Yp) ** 2)**0.5,
                #return np.mean(((y_train - Yp)/y_train) ** 2),

            
            def evaluate_ls(individual):
                """
                First apply linear scaling (ls) to the individual 
                and then evaluate its fitness: MSE (mean squared error)
                """
                func = toolbox.compile(individual)                
                # below call the individual as a function over the inputs                
                Yp = np.array(list(map(func, *X_train.T)))
                Y=y_train.copy()
                # special cases which cannot be handled by np.linalg.lstsq: (1) individual has only a terminal 
                #  (2) individual returns the same value for all test cases, like 'x - x + 10'. np.linalg.lstsq will fail in such cases.
                # That is, the predicated value for all the examples remains identical, which may happen in the evolution.
                if isinstance(Yp, np.ndarray):
                    Q = np.hstack((np.reshape(Yp, (-1, 1)), np.ones((len(Yp), 1))))
                    (individual.a, individual.b), residuals, _, _ = np.linalg.lstsq(Q, Y)   
                    # residuals is the sum of squared errors
                    if residuals.size > 0:
                        return residuals[0] / len(Y),   # MSE
                
                # regarding the above special cases, the optimal linear scaling w.r.t LSM is just the mean of true target values
                individual.a = 0
                individual.b = np.mean(Y)
                return np.mean((Y - individual.b) ** 2)**.5,

            if enable_ls:
                toolbox.register('evaluate', evaluate_ls)
            else:
                toolbox.register('evaluate', evaluate)

                        
            toolbox.register('select', tools.selTournament, tournsize=3)
            # 1. general operators
            toolbox.register('mut_uniform', gep.mutate_uniform, pset=pset, ind_pb=0.05, pb=1)
            toolbox.register('mut_invert', gep.invert, pb=0.1)
            toolbox.register('mut_is_transpose', gep.is_transpose, pb=0.1)
            toolbox.register('mut_ris_transpose', gep.ris_transpose, pb=0.1)
            toolbox.register('mut_gene_transpose', gep.gene_transpose, pb=0.1)
            toolbox.register('cx_1p', gep.crossover_one_point, pb=0.3)
            toolbox.register('cx_2p', gep.crossover_two_point, pb=0.2)
            toolbox.register('cx_gene', gep.crossover_gene, pb=0.1)
            # 2. Dc-specific operators
            toolbox.register('mut_dc', gep.mutate_uniform_dc, ind_pb=0.05, pb=1)
            toolbox.register('mut_invert_dc', gep.invert_dc, pb=0.1)
            toolbox.register('mut_transpose_dc', gep.transpose_dc, pb=0.1)
            # for some uniform mutations, we can also assign the ind_pb a string to indicate our expected number of point mutations in an individual
            toolbox.register('mut_rnc_array_dc', gep.mutate_rnc_array_dc, rnc_gen=toolbox.rnc_gen, ind_pb='0.5p')
            toolbox.pbs['mut_rnc_array_dc'] = 1  # we can also give the probability via the pbs property

            stats = tools.Statistics(key=lambda ind: ind.fitness.values[0])
            stats.register("avg", np.mean)
            
            stats.register("std", np.std)
            stats.register("min", np.min)
            stats.register("max", np.max)

            # size of population and number of generations
            n_pop = 500
            n_gen = 100
                        
            champs = 5
            
            pop = toolbox.population(n=n_pop) # 
            hof = tools.HallOfFame(champs)   # only record the best three individuals ever found in all generations

            startDT = datetime.datetime.now()
            print (str(startDT))
            pop, log = gep.gep_simple(pop, toolbox, n_generations=n_gen, n_elites=1,
                          stats=stats, hall_of_fame=hof, verbose=True)
            
            print ("Evolution times were:\n\nStarted:\t", startDT, "\nEnded:   \t", str(datetime.datetime.now()))
            print(hof[0])
            # print the best symbolic regression we found:
            best_ind = hof[0]
            symplified_best = gep.simplify(best_ind)
            
            if enable_ls:
                symplified_best = best_ind.a * symplified_best + best_ind.b
    
                
            from sympy import *
            init_printing()
            print(symplified_best)
            
            func = toolbox.compile(best_ind); 
            y_pred = np.array(list(map(func, *X_test.T)))

            #%%
            from hydroeval import  kge, nse
            y_pred = np.array(y_pred)
            rmse, r2 = mean_squared_error(y_test, y_pred)**.5, r2_score(y_test, y_pred)
            r=pearsonr(y_test.ravel(), y_pred.ravel())[0] 
            kge_=kge(y_test.ravel(), y_pred.ravel())[0][0]
            print(rmse, r2,r)
                        
            fig = pl.figure(figsize=[8,4])
            pl.plot(y_test, 'r-', y_pred,'b-')
            pl.title(target+'\n'+'RMSE = '+str(rmse)+'\n'+'R$^2$ = '+str(r2)+'\n'+'KGE = '+str(kge_))
            pl.show()
            #
            fig = pl.figure(figsize=[5,5])
            pl.plot(y_test,y_test, 'r-', y_test,y_pred,'bo')
            pl.title(target+'\n'+'RMSE = '+str(rmse)+'\n'+'R$^2$ = '+str(r2)+'\n'+'R = '+str(r))
            pl.show()


#%%
