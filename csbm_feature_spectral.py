

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path


def generate_csbm_features(n, d, sigma, y, v, random_state=None):

   
    np.random.seed(175)
    
    
    v_normalized = v / np.linalg.norm(v)
    
    #generate features
    X = np.zeros((n, d))
    
    for i in range(n):
        # Signal component
        signal = np.sqrt(1.0 / d) * y[i] * v_normalized
        
        # Noise component
        Z_i = np.random.multivariate_normal(np.zeros(d), (1.0 / d) * np.eye(d))
        noise = sigma * Z_i
        
        X[i, :] = signal + noise
    
    return X


def compute_top_eigenvector(XXT):

    n = XXT.shape[0]
    

    eigenvalues, eigenvectors = eigh(XXT)
    idx = np.argsort(eigenvalues)[::-1]  # Sort descending
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    vhat1 = eigenvectors[:, 0]
    lambda1 = eigenvalues[0]
    
    return vhat1, lambda1


def align_labels(pred_labels, true_labels):

    #convert k-means labels 01 to +1-1
    pred_binary = 2 * pred_labels - 1  
    
    
    acc1 = np.mean(pred_binary == true_labels)
    acc2 = np.mean(-pred_binary == true_labels)
    
    if acc1 >= acc2:
        aligned_pred = pred_binary
        accuracy = acc1
    else:
        aligned_pred = -pred_binary
        accuracy = acc2
    
    return aligned_pred, accuracy


def compute_correlation(vhat1, y):
   
    y_normalized = y / np.sqrt(len(y))
    
    
    numerator = np.abs(np.dot(vhat1, y_normalized))
    denominator = np.linalg.norm(vhat1) * np.linalg.norm(y_normalized)
    
    corr = numerator / denominator
    
    return corr


def run_single_trial(n, d, sigma, trial_idx, sigma_idx):

    trial_seed = trial_idx
    np.random.seed(trial_seed)
    
    #generate community labels
    y = np.random.choice([-1, 1], size=n)
    
   
    v = np.random.multivariate_normal(np.zeros(d), (1.0 / d) * np.eye(d))
    
    #features
    X = generate_csbm_features(n, d, sigma, y, v, random_state=trial_seed)
    
    # Compute (1/d) X X^T
    XXT = (1.0 / d) * np.dot(X, X.T)
    
    #top eigenvector
    vhat1, lambda1 = compute_top_eigenvector(XXT)
    
    #correlation with true labels
    corr_with_y = compute_correlation(vhat1, y)
    
    #k-means on eigenvector
    kmeans = KMeans(n_clusters=2, n_init=20, random_state=trial_seed)
    vhat1_reshaped = vhat1.reshape(-1, 1)
    pred_clusters = kmeans.fit_predict(vhat1_reshaped)
    
   
    aligned_pred, accuracy = align_labels(pred_clusters, y)
    
    
    ari = adjusted_rand_score(y, aligned_pred)
    
    return {
        'accuracy': accuracy,
        'ari': ari,
        'corr_with_y': corr_with_y,
        'vhat1': vhat1.copy(),
        'y': y.copy(),
        'aligned_pred': aligned_pred.copy()
    }


def run_experiment(n, d, sigma, sigma_idx, n_trials=200, base_seed=42):

    results_list = []
    
    print(f"Running experiment for σ={sigma} with {n_trials} trials...")
    
    for t in range(n_trials):
        if (t + 1) % 50 == 0:
            print(f"  Trial {t+1}/{n_trials} completed")
        
        result = run_single_trial(n, d, sigma, t, sigma_idx)
        results_list.append(result)
    
    print(f"  Completed all {n_trials} trials\n")
    
    return results_list


def create_trials_dataframe(all_results):

    rows = []
    
    for sigma, results_list in all_results.items():
        for trial_idx, result in enumerate(results_list):
            rows.append({
                'sigma': sigma,
                'trial': trial_idx,
                'accuracy': result['accuracy'],
                'ari': result['ari'],
                'corr_with_y': result['corr_with_y']
            })
    
    trials_df = pd.DataFrame(rows)
    return trials_df


def create_summary_dataframe(all_results):

    rows = []
    
    for sigma, results_list in all_results.items():
        accuracies = [r['accuracy'] for r in results_list]
        aris = [r['ari'] for r in results_list]
        corrs = [r['corr_with_y'] for r in results_list]
        
        row = {
            'sigma': sigma,
            'mean_acc': np.mean(accuracies),
            'std_acc': np.std(accuracies),
            'mean_ari': np.mean(aris),
            'std_ari': np.std(aris),
            'mean_corr': np.mean(corrs),
            'std_corr': np.std(corrs),
            'frac_acc_ge_0p9': np.mean(np.array(accuracies) >= 0.9),
            'frac_acc_ge_0p75': np.mean(np.array(accuracies) >= 0.75)
        }
        rows.append(row)
    
    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.sort_values('sigma')
    
    return summary_df


def plot_accuracy_vs_sigma(trials_df, output_dir='./outputs'):

    fig, ax = plt.subplots(figsize=(8, 6))
    
    sigmas = sorted(trials_df['sigma'].unique())
    data = [trials_df[trials_df['sigma'] == s]['accuracy'].values for s in sigmas]
    
    bp = ax.boxplot(data, labels=[f'{s:.1f}' for s in sigmas], patch_artist=True)
    
    # Color the boxes
    colors = plt.cm.viridis(np.linspace(0, 1, len(sigmas)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_xlabel('Noise Level (σ)', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Accuracy Distribution vs Noise Level', fontsize=14)
    ax.grid(alpha=0.3, axis='y')
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'acc_vs_sigma.png'), dpi=300, bbox_inches='tight')
    print(f"Saved accuracy vs sigma plot to {output_dir}/acc_vs_sigma.png")
    plt.close()


def plot_corr_vs_sigma(trials_df, output_dir='./outputs'):

    fig, ax = plt.subplots(figsize=(8, 6))
    
    sigmas = sorted(trials_df['sigma'].unique())
    data = [trials_df[trials_df['sigma'] == s]['corr_with_y'].values for s in sigmas]
    
    bp = ax.boxplot(data, labels=[f'{s:.1f}' for s in sigmas], patch_artist=True)
    
    # Color the boxes
    colors = plt.cm.viridis(np.linspace(0, 1, len(sigmas)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_xlabel('Noise Level (σ)', fontsize=12)
    ax.set_ylabel('Correlation with True Labels', fontsize=12)
    ax.set_title('Eigenvector Correlation vs Noise Level', fontsize=14)
    ax.grid(alpha=0.3, axis='y')
    ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'corr_vs_sigma.png'), dpi=300, bbox_inches='tight')
    print(f"Saved correlation vs sigma plot to {output_dir}/corr_vs_sigma.png")
    plt.close()


def plot_vhat1_scatter(all_results, output_dir='./outputs'):

    for sigma, results_list in all_results.items():
        # Use trial 0 as representative
        result = results_list[0]
        
        vhat1 = result['vhat1']
        y = result['y']
        indices = np.arange(len(vhat1))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        scatter = ax.scatter(indices, vhat1, c=y, cmap='RdYlBu', 
                            alpha=0.6, s=10, edgecolors='black', linewidths=0.5)
        
        ax.set_xlabel('Node Index', fontsize=12)
        ax.set_ylabel('Eigenvector Value (vhat1)', fontsize=12)
        ax.set_title(f'Top Eigenvector vs True Labels (σ={sigma:.1f})', fontsize=14)
        ax.grid(alpha=0.3)
        
        cbar = plt.colorbar(scatter, ax=ax, label='True Label')
        
        plt.tight_layout()
        filename = f'vhat1_scatter_sigma_{sigma:.1f}.png'.replace('.', 'p')
        plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
        print(f"Saved eigenvector scatter plot to {output_dir}/{filename}")
        plt.close()


def main():
    n = 500
    d = 250
    sigmas = [0.0, 0.1, 0.5, 1.0]
    n_trials = 20
    base_seed = 42
    
    
    output_dir = './outputs'
    Path(output_dir).mkdir(exist_ok=True)
    print(f"Output directory: {output_dir}\n")
    

    all_results = {}
    
    for sigma_idx, sigma in enumerate(sigmas):
        print(f"\n{'='*60}")
        print(f"Experiment: σ = {sigma}")
        print(f"{'='*60}")
        
        results_list = run_experiment(n, d, sigma, sigma_idx, n_trials=n_trials, base_seed=base_seed)
        all_results[sigma] = results_list
    

    print("\n" + "="*60)
    print("CREATING OUTPUT TABLES")
    print("="*60)
    
    trials_df = create_trials_dataframe(all_results)
    summary_df = create_summary_dataframe(all_results)
    

    trials_df.to_csv(os.path.join(output_dir, 'feature_spectral_trials.csv'), index=False)
    print(f"Saved per-trial results to {output_dir}/feature_spectral_trials.csv")
    
    summary_df.to_csv(os.path.join(output_dir, 'feature_spectral_summary.csv'), index=False)
    print(f"Saved summary table to {output_dir}/feature_spectral_summary.csv\n")
    
    
    print("SUMMARY TABLE")
    print("="*60)
    print(summary_df.to_string(index=False))
    print()
    
  
    print("Generating figures...")
    plot_accuracy_vs_sigma(trials_df, output_dir=output_dir)
    plot_corr_vs_sigma(trials_df, output_dir=output_dir)
    plot_vhat1_scatter(all_results, output_dir=output_dir)
    



if __name__ == '__main__':
    main()
