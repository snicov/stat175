import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path


def generate_sbm_graph(n, p, q, y, rng):

    A = np.zeros((n, n), dtype=int)
    
    for i in range(n):
        for j in range(i + 1, n):
            prob = p if y[i] == y[j] else q
            edge = rng.binomial(1, prob)
            A[i, j] = edge
            A[j, i] = edge
    
    return A


def compute_graph_eigenvector(A):

    #degree matrix and Laplacian
    deg = np.sum(A, axis=1)
    D = np.diag(deg)
    L = D - A
    
    n = L.shape[0]
    
    #2 smallest eigenpairs

    eigenvalues, eigenvectors = eigh(L)
    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    e2 = eigenvectors[:, 1]
    lambda2 = eigenvalues[1]
    
    return e2, lambda2


def generate_csbm_features(n, d, sigma, y, rng):

    
    v = rng.multivariate_normal(np.zeros(d), (1.0 / d) * np.eye(d))
    
    # normalize
    v_norm = np.linalg.norm(v)
    
    u = v / v_norm

    
    #features
    X = np.zeros((n, d))
    for i in range(n):
       
        signal = np.sqrt(1.0 / d) * y[i] * u
        
      
        Z_i = rng.multivariate_normal(np.zeros(d), (1.0 / d) * np.eye(d))
        noise = sigma * Z_i
        
        X[i, :] = signal + noise
    
    return X


def compute_feature_eigenvector(X):
    n, d = X.shape
    
    # Compute (1/d) X X^T
    Mx = (1.0 / d) * np.dot(X, X.T)
    

    eigenvalues, eigenvectors = eigh(Mx)
    idx = np.argsort(eigenvalues)[::-1]  # Sort descending
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    vhat1 = eigenvectors[:, 0]
    
    return vhat1


def check_connectivity(A):

    A_sparse = sp.csr_matrix(A)
    n_components, labels = connected_components(A_sparse, directed=False)
    
    is_connected = (n_components == 1)
    
    if n_components == 1:
        lcc_frac = 1.0
    else:
        component_sizes = [np.sum(labels == i) for i in range(n_components)]
        lcc_frac = max(component_sizes) / A.shape[0]
    
    return is_connected, lcc_frac, n_components


def align_labels(pred_labels, true_labels):

    
    pred_binary = np.where(pred_labels == 0, 1, -1)
    
   
    acc1 = np.mean(pred_binary == true_labels)
    acc2 = np.mean(-pred_binary == true_labels)
    
    if acc1 >= acc2:
        aligned_pred = pred_binary
        accuracy = acc1
    else:
        aligned_pred = -pred_binary
        accuracy = acc2
    
    return aligned_pred, accuracy


def cluster_1d(data, y, rng):

    
    data_reshaped = data.reshape(-1, 1)
    
    #standardize
    data_mean = np.mean(data)
    data_std = np.std(data)
    if data_std > 1e-10:
        data_std_scaled = (data - data_mean) / data_std
    else:
        data_std_scaled = data - data_mean
    
    data_std_scaled = data_std_scaled.reshape(-1, 1)
    
    #k-means
    kmeans = KMeans(n_clusters=2, n_init=20, random_state=rng.integers(0, 2**31))
    clusters = kmeans.fit_predict(data_std_scaled)
    
    
    aligned_pred, accuracy = align_labels(clusters, y)
    
    
    y_binary = (y == 1).astype(int)
    ari = adjusted_rand_score(y_binary, clusters)
    
    return accuracy, ari


def cluster_2d(e2, vhat1, y, rng):

    
    B = np.column_stack([e2, vhat1])
    
    
    B_mean = np.mean(B, axis=0)
    B_std = np.std(B, axis=0)
    
    B_std_scaled = (B - B_mean) / B_std_safe
    
    #k-means
    kmeans = KMeans(n_clusters=2, n_init=20, random_state=rng.integers(0, 2**31))
    clusters = kmeans.fit_predict(B_std_scaled)

    aligned_pred, accuracy = align_labels(clusters, y)

    y_binary = (y == 1).astype(int)
    ari = adjusted_rand_score(y_binary, clusters)
    
    return accuracy, ari


def run_single_trial(n, d, p, q, sigma, setting_id, trial_idx, base_seed=175):

    # Create RNG with deterministic seed
    sigma_idx = [0.0, 0.1, 0.5, 1.0].index(sigma)
    setting_idx = ['S1', 'S2', 'S3'].index(setting_id)
    trial_seed = base_seed + trial_idx
    rng = np.random.default_rng(trial_seed)
    
  
    y = rng.choice([-1, 1], size=n)
    
    
    A = generate_sbm_graph(n, p, q, y, rng)
    
   
    avg_degree = np.mean(np.sum(A, axis=1))
    num_edges = np.sum(A) // 2
    is_connected, lcc_frac, n_components = check_connectivity(A)
    
    #graph eigenvector
    e2, lambda2 = compute_graph_eigenvector(A)
    
    #features
    X = generate_csbm_features(n, d, sigma, y, rng)
    
    #feature eigenvector
    vhat1 = compute_feature_eigenvector(X)
    
    #graph-only clustering
    acc_graph, ari_graph = cluster_1d(e2, y, rng)
    
    #feature-only clustering
    acc_feat, ari_feat = cluster_1d(vhat1, y, rng)
    
    #clustering
    acc_joint, ari_joint = cluster_2d(e2, vhat1, y, rng)
    
    return {
        'setting_id': setting_id,
        'p': p,
        'q': q,
        'sigma': sigma,
        'trial': trial_idx,
        'acc_graph': acc_graph,
        'ari_graph': ari_graph,
        'acc_feat': acc_feat,
        'ari_feat': ari_feat,
        'acc_joint': acc_joint,
        'ari_joint': ari_joint,
        'avg_degree': avg_degree,
        'num_edges': num_edges,
        'is_connected': int(is_connected),
        'lcc_frac': lcc_frac,
        'lambda2': lambda2,
        'e2': e2.copy(),
        'vhat1': vhat1.copy(),
        'y': y.copy()
    }


def run_experiment(n, d, p, q, sigma, setting_id, n_trials=20, base_seed=12345):

    results_list = []
    
    print(f"Running {setting_id}: p={p:.6f}, q={q:.6f}, σ={sigma:.1f} ({n_trials} trials)...")
    
    for t in range(n_trials):
        if (t + 1) % 25 == 0:
            print(f"  Trial {t+1}/{n_trials} completed")
        
        result = run_single_trial(n, d, p, q, sigma, setting_id, t, base_seed)
        results_list.append(result)
    
    print(f"  Completed all {n_trials} trials\n")
    
    return results_list


def create_trials_dataframe(all_results):
 
    rows = []
    
    for scenario_key, results_list in all_results.items():
        for result in results_list:
            row = {
                'setting_id': result['setting_id'],
                'p': result['p'],
                'q': result['q'],
                'sigma': result['sigma'],
                'trial': result['trial'],
                'acc_graph': result['acc_graph'],
                'ari_graph': result['ari_graph'],
                'acc_feat': result['acc_feat'],
                'ari_feat': result['ari_feat'],
                'acc_joint': result['acc_joint'],
                'ari_joint': result['ari_joint'],
                'avg_degree': result['avg_degree'],
                'num_edges': result['num_edges'],
                'is_connected': result['is_connected'],
                'lcc_frac': result['lcc_frac'],
                'lambda2': result['lambda2']
            }
            rows.append(row)
    
    return pd.DataFrame(rows)


def create_summary_dataframe(all_results):
  
    rows = []
    
    for scenario_key, results_list in all_results.items():
        # Extract metrics
        acc_graph = [r['acc_graph'] for r in results_list]
        ari_graph = [r['ari_graph'] for r in results_list]
        acc_feat = [r['acc_feat'] for r in results_list]
        ari_feat = [r['ari_feat'] for r in results_list]
        acc_joint = [r['acc_joint'] for r in results_list]
        ari_joint = [r['ari_joint'] for r in results_list]
        avg_degrees = [r['avg_degree'] for r in results_list]
        is_connected_list = [r['is_connected'] for r in results_list]
        lcc_fracs = [r['lcc_frac'] for r in results_list]
        lambda2s = [r['lambda2'] for r in results_list]
        
        # Get first result for p, q, sigma, setting_id
        first_result = results_list[0]
        
        # Compute improvement over best baseline
        mean_acc_graph = np.mean(acc_graph)
        mean_acc_feat = np.mean(acc_feat)
        mean_acc_joint = np.mean(acc_joint)
        improvement = mean_acc_joint - max(mean_acc_graph, mean_acc_feat)
        
        row = {
            'setting_id': first_result['setting_id'],
            'p': first_result['p'],
            'q': first_result['q'],
            'sigma': first_result['sigma'],
            'mean_acc_graph': mean_acc_graph,
            'std_acc_graph': np.std(acc_graph),
            'mean_ari_graph': np.mean(ari_graph),
            'mean_acc_feat': mean_acc_feat,
            'std_acc_feat': np.std(acc_feat),
            'mean_ari_feat': np.mean(ari_feat),
            'mean_acc_joint': mean_acc_joint,
            'std_acc_joint': np.std(acc_joint),
            'mean_ari_joint': np.mean(ari_joint),
            'improvement_over_best_baseline': improvement,
            'mean_avg_degree': np.mean(avg_degrees),
            'frac_connected': np.mean(is_connected_list),
            'mean_lcc_frac': np.mean(lcc_fracs),
            'mean_lambda2': np.mean(lambda2s)
        }
        rows.append(row)
    
    summary_df = pd.DataFrame(rows)
    
    # Sort by setting_id then sigma
    setting_order = {'S1': 1, 'S2': 2, 'S3': 3}
    summary_df['setting_order'] = summary_df['setting_id'].map(setting_order)
    summary_df = summary_df.sort_values(['setting_order', 'sigma'])
    summary_df = summary_df.drop('setting_order', axis=1)
    
    return summary_df


def plot_individual_scenarios(all_results, output_dir='./outputs'):
    """Create individual scatter plots for each scenario."""
    for scenario_key, results_list in all_results.items():
        # Use trial 0 as representative
        result = results_list[0]
        
        e2 = result['e2']
        vhat1 = result['vhat1']
        y = result['y']
        setting_id = result['setting_id']
        p = result['p']
        q = result['q']
        sigma = result['sigma']
        acc_graph = result['acc_graph']
        acc_feat = result['acc_feat']
        acc_joint = result['acc_joint']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        scatter = ax.scatter(e2, vhat1, c=y, cmap='RdYlBu', 
                            alpha=0.6, s=8, edgecolors='black', linewidths=0.3)
        
        ax.set_xlabel('e2 (graph)', fontsize=12)
        ax.set_ylabel('vhat1 (features)', fontsize=12)
        title = f'{setting_id}: p={p:.4f}, q={q:.4f}, σ={sigma:.1f}\n'
        title += f'acc_graph={acc_graph:.3f}, acc_feat={acc_feat:.3f}, acc_joint={acc_joint:.3f}'
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
        
        cbar = plt.colorbar(scatter, ax=ax, label='True Label')
        
        plt.tight_layout()
        filename = f'scenario_{setting_id}_sigma_{sigma:.1f}_scatter.png'.replace('.', 'p')
        plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
        plt.close()


def plot_all_scenarios_grid(all_results, output_dir='./outputs'):
    sigmas = [0.0, 0.1, 0.5, 1.0]
    setting_ids = ['S1', 'S2', 'S3']
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    for row_idx, setting_id in enumerate(setting_ids):
        for col_idx, sigma in enumerate(sigmas):
            # Find matching scenario
            scenario_key = None
            for key, results_list in all_results.items():
                if results_list[0]['setting_id'] == setting_id and results_list[0]['sigma'] == sigma:
                    scenario_key = key
                    break
            
            if scenario_key is None:
                axes[row_idx, col_idx].axis('off')
                continue
            
            result = all_results[scenario_key][0]  # Trial 0
            
            e2 = result['e2']
            vhat1 = result['vhat1']
            y = result['y']
            acc_joint = result['acc_joint']
            
            scatter = axes[row_idx, col_idx].scatter(e2, vhat1, c=y, cmap='RdYlBu',
                                                     alpha=0.6, s=5, edgecolors='black', linewidths=0.2)
            
            axes[row_idx, col_idx].set_xlabel('e2', fontsize=9)
            axes[row_idx, col_idx].set_ylabel('vhat1', fontsize=9)
            axes[row_idx, col_idx].set_title(f'{setting_id}, σ={sigma:.1f}\nacc_joint={acc_joint:.3f}', fontsize=9)
            axes[row_idx, col_idx].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_scenarios_grid.png'), dpi=300, bbox_inches='tight')
    print(f"Saved combined grid plot to {output_dir}/all_scenarios_grid.png")
    plt.close()


def plot_accuracy_heatmap(summary_df, output_dir='./outputs'):
    # Reshape summary to matrix
    setting_ids = ['S1', 'S2', 'S3']
    sigmas = [0.0, 0.1, 0.5, 1.0]
    
    acc_matrix = np.zeros((3, 4))
    improvement_matrix = np.zeros((3, 4))
    
    for i, setting_id in enumerate(setting_ids):
        for j, sigma in enumerate(sigmas):
            row = summary_df[(summary_df['setting_id'] == setting_id) & 
                            (summary_df['sigma'] == sigma)]
            if len(row) > 0:
                acc_matrix[i, j] = row['mean_acc_joint'].values[0]
                improvement_matrix[i, j] = row['improvement_over_best_baseline'].values[0]
    
    # Plot accuracy heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(acc_matrix, cmap='viridis', aspect='auto', vmin=0, vmax=1)
    
    # Add text annotations
    for i in range(3):
        for j in range(4):
            text = ax.text(j, i, f'{acc_matrix[i, j]:.3f}',
                          ha="center", va="center", color="white", fontsize=11, weight='bold')
    
    ax.set_xticks(range(4))
    ax.set_xticklabels([f'{s:.1f}' for s in sigmas])
    ax.set_yticks(range(3))
    ax.set_yticklabels(setting_ids)
    ax.set_xlabel('Noise Level (σ)', fontsize=12)
    ax.set_ylabel('Setting', fontsize=12)
    ax.set_title('Mean Joint Accuracy', fontsize=14)
    
    plt.colorbar(im, ax=ax, label='Accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'mean_accuracy_heatmap.png'), dpi=300, bbox_inches='tight')
    print(f"Saved accuracy heatmap to {output_dir}/mean_accuracy_heatmap.png")
    plt.close()
    
    # Plot improvement heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(improvement_matrix, cmap='RdBu_r', aspect='auto', 
                   vmin=-0.1, vmax=0.1, center=0)
    
    # Add text annotations
    for i in range(3):
        for j in range(4):
            text = ax.text(j, i, f'{improvement_matrix[i, j]:.3f}',
                          ha="center", va="center", 
                          color="white" if abs(improvement_matrix[i, j]) > 0.05 else "black",
                          fontsize=11, weight='bold')
    
    ax.set_xticks(range(4))
    ax.set_xticklabels([f'{s:.1f}' for s in sigmas])
    ax.set_yticks(range(3))
    ax.set_yticklabels(setting_ids)
    ax.set_xlabel('Noise Level (σ)', fontsize=12)
    ax.set_ylabel('Setting', fontsize=12)
    ax.set_title('Improvement Over Best Baseline', fontsize=14)
    
    plt.colorbar(im, ax=ax, label='Improvement')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'improvement_heatmap.png'), dpi=300, bbox_inches='tight')
    print(f"Saved improvement heatmap to {output_dir}/improvement_heatmap.png")
    plt.close()


def plot_accuracy_bars(summary_df, output_dir='./outputs'):
    setting_ids = ['S1', 'S2', 'S3']
    sigmas = [0.0, 0.1, 0.5, 1.0]
    
    x = np.arange(len(setting_ids))
    width = 0.2
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for col_idx, sigma in enumerate(sigmas):
        ax = axes[col_idx]
        
        acc_graph = []
        acc_feat = []
        acc_joint = []
        
        for setting_id in setting_ids:
            row = summary_df[(summary_df['setting_id'] == setting_id) & 
                            (summary_df['sigma'] == sigma)]
            if len(row) > 0:
                acc_graph.append(row['mean_acc_graph'].values[0])
                acc_feat.append(row['mean_acc_feat'].values[0])
                acc_joint.append(row['mean_acc_joint'].values[0])
            else:
                acc_graph.append(0)
                acc_feat.append(0)
                acc_joint.append(0)
        
        x_pos = x - width
        ax.bar(x_pos, acc_graph, width, label='Graph-only', alpha=0.8)
        x_pos = x
        ax.bar(x_pos, acc_feat, width, label='Feature-only', alpha=0.8)
        x_pos = x + width
        ax.bar(x_pos, acc_joint, width, label='Joint', alpha=0.8)
        
        ax.set_xlabel('Setting', fontsize=11)
        ax.set_ylabel('Mean Accuracy', fontsize=11)
        ax.set_title(f'σ = {sigma:.1f}', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(setting_ids)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3, axis='y')
        ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'accuracy_bars.png'), dpi=300, bbox_inches='tight')
    print(f"Saved accuracy bar chart to {output_dir}/accuracy_bars.png")
    plt.close()


def main():
    #params
    n = 500
    d = 250
    base_seed = 12345
    n_trials = 20
    
   
    output_dir = './outputs'
    Path(output_dir).mkdir(exist_ok=True)
    print(f"Output directory: {output_dir}\n")
    
   
    log_n = np.log(n)
    
    settings = [
        ('S1', 0.8, 0.6),
        ('S2', 4 * log_n**2 / (3 * n), log_n**2 / n),
        ('S3', 4 / (3 * n), 1 / n)
    ]
    
    sigmas = [0.0, 0.1, 0.5, 1.0]
    
    
    all_results = {}
    
    print("="*60)
    print("RUNNING JOINT EMBEDDING EXPERIMENTS")
    print("="*60)
    print()
    
    for setting_id, p, q in settings:
        for sigma in sigmas:
            scenario_key = f"{setting_id}_sigma_{sigma:.1f}"
            
            results_list = run_experiment(n, d, p, q, sigma, setting_id, 
                                        n_trials=n_trials, base_seed=base_seed)
            all_results[scenario_key] = results_list
    
   
    print("="*60)
    print("CREATING OUTPUT TABLES")
    print("="*60)
    
    trials_df = create_trials_dataframe(all_results)
    summary_df = create_summary_dataframe(all_results)
    
    
    trials_df.to_csv(os.path.join(output_dir, 'joint_trials.csv'), index=False)
    print(f"Saved per-trial results to {output_dir}/joint_trials.csv")
    
    summary_df.to_csv(os.path.join(output_dir, 'joint_summary.csv'), index=False)
    print(f"Saved summary table to {output_dir}/joint_summary.csv\n")
    
   
    print("SUMMARY TABLE")
    print("="*60)
    print(summary_df.to_string(index=False))
    print()
    
   
    print("Generating figures...")
    plot_individual_scenarios(all_results, output_dir=output_dir)
    print(f"Saved individual scenario plots to {output_dir}/")
    plot_all_scenarios_grid(all_results, output_dir=output_dir)
    plot_accuracy_heatmap(summary_df, output_dir=output_dir)
    plot_accuracy_bars(summary_df, output_dir=output_dir)
    


if __name__ == '__main__':
    main()
