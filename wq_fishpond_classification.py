import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_score, recall_score, classification_report
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.model_selection import cross_val_score, StratifiedKFold

# Pymoo imports
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination

import warnings
from tabulate import tabulate

# Suppress all warnings
warnings.filterwarnings('ignore')

# Optional: specifically suppress sklearn convergence warnings if you want to be more targeted
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# Configurações Globais
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

class WaterQualityEnsemble:
    def __init__(self, data_path):
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.le = LabelEncoder()
        self.feature_names = None
        
        # Definição dos Modelos e seus Espaços de Busca de Hiperparâmetros
        # Formato: 'param_name': (tipo, min, max)
        # Tipo 0: Int, Tipo 1: Float Linear, Tipo 2: Float Logarítmico
        self.model_configs = {
            'RF': {
                'model': RandomForestClassifier(random_state=RANDOM_STATE),
                'params': {
                    'n_estimators': ('int', 50, 200),
                    'max_depth': ('int', 5, 30),
                    'min_samples_split': ('int', 2, 10)
                }
            },
            'SVM': {
                'model': SVC(probability=True, random_state=RANDOM_STATE),
                'params': {
                    'C': ('log-float', 1e-1, 1e2),
                    'gamma': ('log-float', 1e-3, 1.0)
                }
            },
            'KNN': {
                'model': KNeighborsClassifier(),
                'params': {
                    'n_neighbors': ('int', 3, 15)
                }
            },
            'LR': {
                'model': LogisticRegression(multi_class='multinomial', max_iter=1000, random_state=RANDOM_STATE),
                'params': {
                    'C': ('log-float', 1e-2, 1e2)
                }
            },
            # 'GB': {
            #     'model': GradientBoostingClassifier(random_state=RANDOM_STATE),
            #     'params': {
            #         'n_estimators': ('int', 50, 150),
            #         'learning_rate': ('log-float', 0.01, 0.3),
            #         'max_depth': ('int', 3, 10)
            #     }
            # },
        }
        
        # Modelos com configurações padrão para comparação standalone
        self.standalone_models = {
            'SVM_standalone': SVC(probability=True, random_state=RANDOM_STATE),
            'KNN_standalone': KNeighborsClassifier(),
            'LR_standalone': LogisticRegression(multi_class='multinomial', max_iter=1000, random_state=RANDOM_STATE),
            'RF_standalone': RandomForestClassifier(random_state=RANDOM_STATE),
            'GB_standalone': GradientBoostingClassifier(random_state=RANDOM_STATE)
        }

    def load_and_preprocess(self):
        # Carregar dados (ajustar separador conforme necessário)
        try:
            df = pd.read_csv(self.data_path, sep=',')
            # Verificação rápida se leu corretamente, senão tenta ponto e vírgula
            if df.shape[1] < 2:
                df = pd.read_csv(self.data_path, sep=';')
        except FileNotFoundError:
            print(f"Erro: Arquivo {self.data_path} não encontrado.")
            return None

        # Tratamento de Nulos (se houver)
        df = df.dropna()

        X = df.drop('Water Quality', axis=1)
        y = df['Water Quality']
        
        # Encode target
        y = self.le.fit_transform(y)
        self.feature_names = X.columns.tolist()
        self.class_names = self.le.classes_
        
        # Split Estratificado
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
        )
        
        # Normalização
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        return X_train, X_test, y_train, y_test

class JointOptimizationProblem(ElementwiseProblem):
    """
    Problema de Otimização Conjunta:
    1. Seleção de Features (Máscara Binária)
    2. Pesos do Ensemble (Pesos Contínuos)
    3. Hiperparâmetros dos Modelos Base (Misto)
    """
    
    def __init__(self, X_train, y_train, X_val, y_val, model_configs, n_features):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.model_configs = model_configs
        self.model_names = list(model_configs.keys())
        self.n_models = len(self.model_names)
        self.n_features = n_features
        
        # Cálculo do número de variáveis de decisão (genes)
        # 1. Features
        self.idx_feat_end = self.n_features
        
        # 2. Pesos dos Modelos
        self.idx_weight_end = self.idx_feat_end + self.n_models
        
        # 3. Hiperparâmetros
        self.hp_mapping = [] # Lista de (ModelName, ParamName, Type, Min, Max)
        for name in self.model_names:
            params = self.model_configs[name]['params']
            for pname, pconf in params.items():
                self.hp_mapping.append((name, pname) + pconf)
        
        self.n_hp_vars = len(self.hp_mapping)
        n_vars = self.idx_weight_end + self.n_hp_vars
        
        super().__init__(n_var=n_vars, n_obj=3, xl=0.0, xu=1.0)

    def _decode_hyperparameters(self, x_hp):
        """Converte vetor [0,1] em dicionário de parâmetros reais."""
        decoded_params = {name: {} for name in self.model_names}
        
        for i, (name, param, ptype, pmin, pmax) in enumerate(self.hp_mapping):
            val_norm = x_hp[i]
            
            if ptype == 'int':
                val_real = int(round(pmin + val_norm * (pmax - pmin)))
            elif ptype == 'log-float':
                # Log scale interpolation: 10^(log10(min) + val * (log10(max) - log10(min)))
                log_min, log_max = np.log10(pmin), np.log10(pmax)
                val_real = 10 ** (log_min + val_norm * (log_max - log_min))
            else: # float linear
                val_real = pmin + val_norm * (pmax - pmin)
                
            decoded_params[name][param] = val_real
            
        return decoded_params

    def _evaluate(self, x, out, *args, **kwargs):
        # 1. Decodificar Features
        feature_mask = x[:self.idx_feat_end] > 0.5
        n_selected = np.sum(feature_mask)
        
        if n_selected == 0:
            out["F"] = [self.n_features, self.n_models, 1.0] # Penalidade máxima
            return
            
        # 2. Decodificar Pesos
        raw_weights = x[self.idx_feat_end:self.idx_weight_end]
        active_weights = np.copy(raw_weights)
        active_weights[active_weights < 0.05] = 0 # Thresholding
        sum_w = np.sum(active_weights)
        
        if sum_w == 0:
            out["F"] = [n_selected, self.n_models, 1.0]
            return
        
        norm_weights = active_weights / sum_w
        
        # 3. Decodificar Hiperparâmetros
        hp_genes = x[self.idx_weight_end:]
        model_params = self._decode_hyperparameters(hp_genes)
        
        # 4. Avaliação (Treino + Validação)
        X_train_sel = self.X_train[:, feature_mask]
        X_val_sel = self.X_val[:, feature_mask]
        
        final_proba = np.zeros((len(self.y_val), len(np.unique(self.y_val))))
        used_models_count = 0
        
        for i, name in enumerate(self.model_names):
            weight = norm_weights[i]
            if weight > 0:
                # Instancia novo modelo com hiperparâmetros otimizados
                base_model = self.model_configs[name]['model']
                model = clone(base_model)
                model.set_params(**model_params[name])
                
                # Treina no subconjunto de features
                model.fit(X_train_sel, self.y_train)
                
                # Prediz
                proba = model.predict_proba(X_val_sel)
                final_proba += weight * proba
                used_models_count += 1
        
        y_pred = np.argmax(final_proba, axis=1)
        acc = accuracy_score(self.y_val, y_pred)
        
        # Objetivos: Min(Features), Min(Modelos), Min(Erro)
        out["F"] = [n_selected, used_models_count, 1.0 - acc]


class ModelComparer:
    """Classe para comparar o ensemble otimizado com modelos standalone"""
    
    def __init__(self, ensemble_obj, X_train, X_test, y_train, y_test, feature_names, class_names):
        self.ensemble = ensemble_obj
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = feature_names
        self.class_names = class_names
        self.results = {}
        
    def train_standalone_models(self):
        """Treina todos os modelos standalone com configurações padrão"""
        print("\n" + "="*60)
        print("TREINANDO MODELOS STANDALONE (configurações padrão)")
        print("="*60)
        
        for name, model in self.ensemble.standalone_models.items():
            print(f"\nTreinando {name}...")
            
            # Validação cruzada para estimar performance
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            cv_scores = cross_val_score(model, self.X_train, self.y_train, 
                                        cv=cv, scoring='accuracy')
            
            # Treino final
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            
            # Métricas
            acc = accuracy_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            prec = precision_score(self.y_test, y_pred, average='weighted')
            rec = recall_score(self.y_test, y_pred, average='weighted')
            
            self.results[name] = {
                'model': model,
                'accuracy': acc,
                'f1_score': f1,
                'precision': prec,
                'recall': rec,
                'cv_mean': np.mean(cv_scores),
                'cv_std': np.std(cv_scores),
                'predictions': y_pred
            }
            
            print(f"  Acurácia (teste): {acc:.2%}")
            print(f"  Acurácia CV: {np.mean(cv_scores):.2%} (±{np.std(cv_scores):.2%})")
    
    def evaluate_optimized_ensemble(self, ensemble_config):
        """Avalia o ensemble otimizado"""
        print("\n" + "="*60)
        print("AVALIANDO ENSEMBLE OTIMIZADO")
        print("="*60)
        
        mask = ensemble_config['mask']
        final_weights = ensemble_config['weights']
        best_params = ensemble_config['params']
        
        X_train_sel = self.X_train[:, mask]
        X_test_sel = self.X_test[:, mask]
        
        # Validação cruzada do ensemble
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = []
        
        for train_idx, val_idx in cv.split(X_train_sel, self.y_train):
            # Treinar ensemble na dobra de treino
            fold_proba = np.zeros((len(val_idx), len(np.unique(self.y_train))))
            
            for i, name in enumerate(self.ensemble.model_configs.keys()):
                if final_weights[i] > 0:
                    model = clone(self.ensemble.model_configs[name]['model'])
                    model.set_params(**best_params[name])
                    model.fit(X_train_sel[train_idx], self.y_train[train_idx])
                    
                    # Predição na dobra de validação
                    proba = model.predict_proba(X_train_sel[val_idx])
                    fold_proba += final_weights[i] * proba
            
            y_pred_fold = np.argmax(fold_proba, axis=1)
            acc_fold = accuracy_score(self.y_train[val_idx], y_pred_fold)
            cv_scores.append(acc_fold)
        
        # Treino final com todos os dados
        final_test_proba = np.zeros((len(self.y_test), len(np.unique(self.y_test))))
        
        for i, name in enumerate(self.ensemble.model_configs.keys()):
            if final_weights[i] > 0:
                model = clone(self.ensemble.model_configs[name]['model'])
                model.set_params(**best_params[name])
                model.fit(X_train_sel, self.y_train)
                final_test_proba += final_weights[i] * model.predict_proba(X_test_sel)
        
        y_pred = np.argmax(final_test_proba, axis=1)
        
        # Métricas
        acc = accuracy_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred, average='weighted')
        prec = precision_score(self.y_test, y_pred, average='weighted')
        rec = recall_score(self.y_test, y_pred, average='weighted')
        
        self.results['Ensemble_Otimizado'] = {
            'model': 'Ensemble Otimizado',
            'accuracy': acc,
            'f1_score': f1,
            'precision': prec,
            'recall': rec,
            'cv_mean': np.mean(cv_scores),
            'cv_std': np.std(cv_scores),
            'predictions': y_pred,
            'selected_features': np.sum(mask),
            'model_weights': final_weights
        }
        
        print(f"Features selecionadas: {np.sum(mask)}/{len(mask)}")
        print(f"Acurácia (teste): {acc:.2%}")
        print(f"Acurácia CV: {np.mean(cv_scores):.2%} (±{np.std(cv_scores):.2%})")
    
    def compare_performance(self):
        """Compara o desempenho de todos os modelos"""
        print("\n" + "="*60)
        print("COMPARAÇÃO DE DESEMPENHO")
        print("="*60)
        
        # Tabela comparativa
        table_data = []
        headers = ["Modelo", "Acurácia", "F1-Score", "Precision", "Recall", "CV Mean", "CV Std"]
        
        for name, metrics in self.results.items():
            model_name = name.replace('_standalone', '')
            table_data.append([
                model_name,
                f"{metrics['accuracy']:.4f}",
                f"{metrics['f1_score']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['cv_mean']:.4f}",
                f"{metrics['cv_std']:.4f}"
            ])
        
        # Ordena por acurácia
        table_data.sort(key=lambda x: float(x[1]), reverse=True)
        
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        
        # Plot comparativo
        self.plot_comparison()
        
        # Teste estatístico simples (comparação com o melhor modelo standalone)
        best_standalone = max([(k, v) for k, v in self.results.items() 
                              if k != 'Ensemble_Otimizado'], 
                             key=lambda x: x[1]['accuracy'])
        
        ensemble_acc = self.results['Ensemble_Otimizado']['accuracy']
        standalone_acc = best_standalone[1]['accuracy']
        
        print(f"\nMelhor modelo standalone: {best_standalone[0]} ({standalone_acc:.2%})")
        print(f"Ensemble otimizado: {ensemble_acc:.2%}")
        
        if ensemble_acc > standalone_acc:
            improvement = ((ensemble_acc - standalone_acc) / standalone_acc) * 100
            print(f"✓ Melhoria do ensemble: {improvement:.1f}%")
        else:
            print("✗ Ensemble não superou o melhor modelo standalone")
    
    def plot_comparison(self):
        """Plota gráficos comparativos"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Extrai dados para plotagem
        model_names = []
        accuracies = []
        f1_scores = []
        cv_means = []
        cv_stds = []
        
        for name, metrics in self.results.items():
            model_names.append(name.replace('_standalone', ''))
            accuracies.append(metrics['accuracy'])
            f1_scores.append(metrics['f1_score'])
            cv_means.append(metrics['cv_mean'])
            cv_stds.append(metrics['cv_std'])
        
        # Gráfico 1: Acurácia
        axes[0, 0].barh(model_names, accuracies, color='skyblue')
        axes[0, 0].set_xlabel('Acurácia')
        axes[0, 0].set_title('Comparação de Acurácia no Conjunto de Teste')
        axes[0, 0].set_xlim([0, 1])
        
        # Gráfico 2: F1-Score
        axes[0, 1].barh(model_names, f1_scores, color='lightgreen')
        axes[0, 1].set_xlabel('F1-Score (weighted)')
        axes[0, 1].set_title('Comparação de F1-Score')
        axes[0, 1].set_xlim([0, 1])
        
        # Gráfico 3: Validação Cruzada
        x_pos = np.arange(len(model_names))
        axes[1, 0].bar(x_pos, cv_means, yerr=cv_stds, capsize=5, color='salmon', alpha=0.7)
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[1, 0].set_ylabel('Acurácia Média')
        axes[1, 0].set_title('Validação Cruzada (5-fold)')
        axes[1, 0].set_ylim([0, 1])
        
        # Gráfico 4: Matriz de Confusão do Ensemble
        ensemble_pred = self.results['Ensemble_Otimizado']['predictions']
        cm = confusion_matrix(self.y_test, ensemble_pred)
        im = axes[1, 1].imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        axes[1, 1].set_title('Matriz de Confusão - Ensemble Otimizado')
        axes[1, 1].set_ylabel('Real')
        axes[1, 1].set_xlabel('Predito')
        
        # Adiciona valores na matriz
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                axes[1, 1].text(j, i, format(cm[i, j], 'd'),
                               ha="center", va="center",
                               color="white" if cm[i, j] > thresh else "black")
        
        plt.tight_layout()
        plt.show()
    
    def print_detailed_reports(self):
        """Imprime relatórios detalhados de classificação"""
        print("\n" + "="*60)
        print("RELATÓRIOS DETALHADOS DE CLASSIFICAÇÃO")
        print("="*60)
        
        # Relatório do Ensemble
        print("\n1. ENSEMBLE OTIMIZADO:")
        print("-" * 40)
        ensemble_pred = self.results['Ensemble_Otimizado']['predictions']
        print(classification_report(self.y_test, ensemble_pred, 
                                   target_names=self.class_names))
        
        # Relatório do melhor standalone
        best_standalone = max([(k, v) for k, v in self.results.items() 
                              if k != 'Ensemble_Otimizado'], 
                             key=lambda x: x[1]['accuracy'])
        
        print(f"\n2. MELHOR MODELO STANDALONE ({best_standalone[0]}):")
        print("-" * 40)
        best_pred = best_standalone[1]['predictions']
        print(classification_report(self.y_test, best_pred,
                                   target_names=self.class_names))

# ==========================================
# EXECUÇÃO PRINCIPAL
# ==========================================
if __name__ == "__main__":
    # 1. Setup de Dados
    ensemble = WaterQualityEnsemble("./data/WQD.csv")
    data = ensemble.load_and_preprocess()
    
    if data:
        X_train, X_test, y_train, y_test = data
        
        # Split interno para otimização (Treino vs Validação)
        X_opt_train, X_opt_val, y_opt_train, y_opt_val = train_test_split(
            X_train, y_train, test_size=0.60, stratify=y_train, random_state=RANDOM_STATE
        )
        
        print(f"Dados Carregados. Features: {X_train.shape[1]}. Classes: {len(np.unique(y_train))}")
        print("Iniciando Otimização Conjunta (Features + Pesos + Hiperparâmetros)...")
        
        # 2. Definição do Problema
        problem = JointOptimizationProblem(
            X_opt_train, y_opt_train, X_opt_val, y_opt_val,
            ensemble.model_configs,
            n_features=X_train.shape[1]
        )
        
        # 3. Algoritmo Genético (NSGA-II)
        algorithm = NSGA2(
            pop_size=40,
            n_offsprings=10,
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            eliminate_duplicates=True
        )
        
        # Critério de Parada
        termination = get_termination("n_gen", 30)
        
        # Execução
        res = minimize(problem, algorithm, termination, seed=RANDOM_STATE, verbose=True)
        
        # 4. Seleção da Melhor Solução
        best_idx = np.argsort(res.F[:, 2])[0]
        best_genome = res.X[best_idx]
        best_objectives = res.F[best_idx]
        
        print(f"\nMelhor Solução - Erro Val: {best_objectives[2]:.4f}, "
              f"Feats: {int(best_objectives[0])}, Models: {int(best_objectives[1])}")
        
        # --- Reconstrução do Modelo Final ---
        
        # A. Decodificar Features
        idx_feat = problem.idx_feat_end
        mask = best_genome[:idx_feat] > 0.5
        selected_feats_names = np.array(ensemble.feature_names)[mask]
        
        print(f"\nFeatures Selecionadas ({len(selected_feats_names)}):")
        print(list(selected_feats_names))
        
        # B. Decodificar Pesos
        idx_w = problem.idx_weight_end
        raw_w = best_genome[idx_feat:idx_w]
        raw_w[raw_w < 0.05] = 0
        final_weights = raw_w / raw_w.sum()
        
        # C. Decodificar Hiperparâmetros
        hp_genes = best_genome[idx_w:]
        best_params = problem._decode_hyperparameters(hp_genes)
        
        print("\nConfiguração Final do Ensemble:")
        for i, name in enumerate(ensemble.model_configs.keys()):
            w = final_weights[i]
            if w > 0:
                print(f"[{name}] Peso: {w:.4f} | Params: {best_params[name]}")
        
        # 5. Comparação com modelos standalone
        comparer = ModelComparer(ensemble, X_train, X_test, y_train, y_test,
                               ensemble.feature_names, ensemble.class_names)
        
        # Configuração do ensemble otimizado
        ensemble_config = {
            'mask': mask,
            'weights': final_weights,
            'params': best_params
        }
        
        # Treinar e comparar todos os modelos
        comparer.train_standalone_models()
        comparer.evaluate_optimized_ensemble(ensemble_config)
        comparer.compare_performance()
        comparer.print_detailed_reports()
        
        # 6. Avaliação Adicional: Ensemble Simples (média)
        print("\n" + "="*60)
        print("ENSEMBLE SIMPLES (MÉDIA DOS MODELOS)")
        print("="*60)
        
        # Usando todas as features para o ensemble simples
        simple_ensemble_proba = np.zeros((len(y_test), len(np.unique(y_test))))
        
        for name, model in ensemble.standalone_models.items():
            if 'RF' not in name and 'GB' not in name:  # Usa apenas modelos do ensemble original
                model.fit(X_train, y_train)
                simple_ensemble_proba += model.predict_proba(X_test)
        
        simple_ensemble_proba /= len([m for m in ensemble.standalone_models if 'RF' not in m and 'GB' not in m])
        y_pred_simple_ensemble = np.argmax(simple_ensemble_proba, axis=1)
        
        acc_simple = accuracy_score(y_test, y_pred_simple_ensemble)
        print(f"Acurácia do Ensemble Simples (média): {acc_simple:.2%}")
        
        # Comparação final
        ensemble_acc = comparer.results['Ensemble_Otimizado']['accuracy']
        print(f"\nRESUMO FINAL:")
        print(f"Ensemble Otimizado: {ensemble_acc:.2%}")
        print(f"Ensemble Simples: {acc_simple:.2%}")
        
        if ensemble_acc > acc_simple:
            improvement = ((ensemble_acc - acc_simple) / acc_simple) * 100
            print(f"✓ Otimização melhorou em {improvement:.1f}% em relação ao ensemble simples")