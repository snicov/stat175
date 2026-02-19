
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


def generate_sbm_graph(n, p, q, y, random_state = 175):

    np.random.seed(random_state)

    A = np.zeros((n, n), dtype=int)
    
    # edges
    for i in range(n):
        for j in range(i + 1, n):
            # edge probability based on community labels
            if y[i] == y[j]:
                prob = p
            else:
                prob = q
            
            # Sample edge
            edge = np.random.binomial(1, prob)
            A[i, j] = edge
            A[j, i] = edge  # Symmetric
    
    return A


def compute_laplacian(A):

    #degree matrix
    degrees = np.sum(A, axis=1)
    D = np.diag(degrees)
    
    #Laplacian
    L = D - A
    
    return L


def spectral_clustering(A, k=2):

    L = compute_laplacian(A)
    

    eigenvalues, eigenvectors = eigh(L)
    idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    e2 = eigenvectors[:, 1]
    lambda2 = eigenvalues[1]
    
    return e2, lambda2


def align_labels(pred_labels, true_labels):

    # Convert k-means labels (0,1) to {+1, -1}
    pred_binary = 2 * pred_labels - 1  # Maps 0->-1, 1->+1
    
    # Try both sign flips
    acc1 = np.mean(pred_binary == true_labels)
    acc2 = np.mean(-pred_binary == true_labels)
    
    if acc1 >= acc2:
        aligned_pred = pred_binary
        accuracy = acc1
    else:
        aligned_pred = -pred_binary
        accuracy = acc2
    
    return aligned_pred, accuracy


def check_connectivity(A):

    A_sparse = sp.csr_matrix(A)
    n_components, labels = connected_components(A_sparse, directed=False)
    
    if n_components == 1:
        is_connected = True
        largest_component_size = A.shape[0]
    else:
        is_connected = False
        component_sizes = [np.sum(labels == i) for i in range(n_components)]
        largest_component_size = max(component_sizes)
    
    return is_connected, largest_component_size


def run_single_trial(n, p, q, trial_idx):

    #random seed for this trial
    np.random.seed(trial_idx)
    
    #community labels uniformly at random
    y = np.random.choice([-1, 1], size=n)
    
    #SBM graph
    A = generate_sbm_graph(n, p, q, y, random_state=trial_idx)
    
    #graph statistics
    avg_degree = np.mean(np.sum(A, axis=1))
    n_edges = np.sum(A) // 2  # divide by 2 since symmetric
    is_connected, largest_comp_size = check_connectivity(A)
    
    #spectral clustering
    e2, lambda2 = spectral_clustering(A, k=2)
    
    #k-means on eigenvector
    kmeans = KMeans(n_clusters=2, n_init=20, random_state=trial_idx)
    e2_reshaped = e2.reshape(-1, 1)
    pred_clusters = kmeans.fit_predict(e2_reshaped)
    
    #align labels and compute accuracy
    aligned_pred, accuracy = align_labels(pred_clusters, y)
    
    #compute ARI
    ari = adjusted_rand_score(y, aligned_pred)
    
    return {
        'accuracy': accuracy,
        'ari': ari,
        'avg_degree': avg_degree,
        'n_edges': n_edges,
        'is_connected': is_connected,
        'largest_comp_size': largest_comp_size,
        'lambda2': lambda2,
        'e2': e2.copy(),
        'y': y.copy(),
        'aligned_pred': aligned_pred.copy()
    }


def run_experiment(n, p, q, n_trials=100):

    results_list = []
    
    print(f"Running experiment for (p={p:.6f}, q={q:.6f}) with {n_trials} trials...")
    
    for t in range(n_trials):
        if (t + 1) % 20 == 0:
            print(f"  Trial {t+1}/{n_trials} completed")
        
        result = run_single_trial(n, p, q, t)
        results_list.append(result)
    
    print(f"  Completed all {n_trials} trials\n")
    
    return results_list


def create_summary_table(all_results):

    rows = []
    
    for (p, q), results_list in all_results.items():
        n = len(results_list[0]['y'])  # Get n from first trial
        
        # Extract metrics
        accuracies = [r['accuracy'] for r in results_list]
        aris = [r['ari'] for r in results_list]
        avg_degrees = [r['avg_degree'] for r in results_list]
        n_edges_list = [r['n_edges'] for r in results_list]
        is_connected_list = [r['is_connected'] for r in results_list]
        largest_comp_sizes = [r['largest_comp_size'] for r in results_list]
        
        #expected degrees (assuming equal community sizes)
        expected_within_degree = (n/2 - 1) * p  # n/2 nodes in same community (excluding self)
        expected_between_degree = (n/2) * q  # n/2 nodes in other community
        
        # Summary statistics
        row = {
            'p': p,
            'q': q,
            'expected_within_degree': expected_within_degree,
            'expected_between_degree': expected_between_degree,
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'mean_ari': np.mean(aris),
            'std_ari': np.std(aris),
            'frac_accuracy_ge_0.9': np.mean(np.array(accuracies) >= 0.9),
            'mean_avg_degree': np.mean(avg_degrees),
            'mean_n_edges': np.mean(n_edges_list),
            'frac_connected': np.mean(is_connected_list),
            'mean_largest_comp_frac': np.mean([s/n for s in largest_comp_sizes])
        }
        rows.append(row)
    
    summary_df = pd.DataFrame(rows)
    
    #reorder columns
    col_order = ['p', 'q', 'expected_within_degree', 'expected_between_degree',
                 'mean_accuracy', 'std_accuracy', 'mean_ari', 'std_ari',
                 'frac_accuracy_ge_0.9', 'mean_avg_degree', 'mean_n_edges',
                 'frac_connected', 'mean_largest_comp_frac']
    existing_cols = [col for col in col_order if col in summary_df.columns]
    summary_df = summary_df[existing_cols]
    
    return summary_df


def plot_accuracy_distributions(all_results, output_dir='./outputs'):
    
    n_settings = len(all_results)
    fig, axes = plt.subplots(1, n_settings, figsize=(5*n_settings, 5))
    
    if n_settings == 1:
        axes = [axes]
    
    for idx, ((p, q), results_list) in enumerate(all_results.items()):
        accuracies = [r['accuracy'] for r in results_list]
        
        axes[idx].hist(accuracies, bins=20, edgecolor='black', alpha=0.7)
        axes[idx].axvline(np.mean(accuracies), color='red', linestyle='--', 
                         linewidth=2, label=f'Mean: {np.mean(accuracies):.3f}')
        axes[idx].set_xlabel('Accuracy', fontsize=12)
        axes[idx].set_ylabel('Frequency', fontsize=12)
        axes[idx].set_title(f'Setting {idx+1}: p={p:.4f}, q={q:.4f}', fontsize=14)
        axes[idx].legend()
        axes[idx].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'accuracy_distributions.png'), dpi=300, bbox_inches='tight')
    print(f"Saved accuracy distribution plot to {output_dir}/accuracy_distributions.png")
    plt.close()


def plot_eigenvector_visualization(all_results, output_dir='./outputs'):
    n_settings = len(all_results)
    fig, axes = plt.subplots(2, n_settings, figsize=(5*n_settings, 10))
    
    if n_settings == 1:
        axes = axes.reshape(2, 1)
    
    for idx, ((p, q), results_list) in enumerate(all_results.items()):
        # Use a representative trial (e.g., one with median accuracy)
        accuracies = [r['accuracy'] for r in results_list]
        median_idx = np.argsort(accuracies)[len(accuracies) // 2]
        result = results_list[median_idx]
        
        e2 = result['e2']
        y = result['y']
        pred = result['aligned_pred']
        indices = np.arange(len(e2))
        
        # Plot 1: True labels
        scatter1 = axes[0, idx].scatter(indices, e2, c=y, cmap='RdYlBu', 
                                       alpha=0.6, s=10, edgecolors='black', linewidths=0.5)
        axes[0, idx].set_xlabel('Node Index', fontsize=12)
        axes[0, idx].set_ylabel('Eigenvector Value (e2)', fontsize=12)
        axes[0, idx].set_title(f'Setting {idx+1}: True Labels\n(p={p:.4f}, q={q:.4f})', fontsize=14)
        axes[0, idx].grid(alpha=0.3)
        plt.colorbar(scatter1, ax=axes[0, idx], label='True Label')
        
        # Plot 2: Predicted labels
        scatter2 = axes[1, idx].scatter(indices, e2, c=pred, cmap='RdYlBu', 
                                       alpha=0.6, s=10, edgecolors='black', linewidths=0.5)
        axes[1, idx].set_xlabel('Node Index', fontsize=12)
        axes[1, idx].set_ylabel('Eigenvector Value (e2)', fontsize=12)
        axes[1, idx].set_title(f'Setting {idx+1}: Predicted Labels\n(Accuracy: {result["accuracy"]:.3f})', fontsize=14)
        axes[1, idx].grid(alpha=0.3)
        plt.colorbar(scatter2, ax=axes[1, idx], label='Predicted Label')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'eigenvector_visualization.png'), dpi=300, bbox_inches='tight')
    print(f"Saved eigenvector visualization to {output_dir}/eigenvector_visualization.png")
    plt.close()


def main():
    #parameters
    n = 500
    n_trials = 100
    base_seed = 42
    
    #output directory
    output_dir = './outputs'
    Path(output_dir).mkdir(exist_ok=True)
    print(f"Output directory: {output_dir}\n")
    
    #parameter settings
    settings = [
        (0.8, 0.6, "Setting 1: Dense (p=0.8, q=0.6)"),
        (4 * np.log(n)**2 / (3 * n), np.log(n)**2 / n, "Setting 2: (p≈4log²(n)/(3n), q≈log²(n)/n)"),
        (4 / (3 * n), 1 / n, "Setting 3: Sparse (p≈4/(3n), q≈1/n)")
    ]
    
    #run experiments
    all_results = {}
    
    for p, q, description in settings:
        print(f"\n{'='*60}")
        print(description)
        print(f"{'='*60}")
        results_list = run_experiment(n, p, q, n_trials=n_trials)
        all_results[(p, q)] = results_list
    
    #create summary table
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    summary_df = create_summary_table(all_results)
    print(summary_df.to_string(index=False))
    print()
    
    #save summary table
    summary_df.to_csv(os.path.join(output_dir, 'summary_table.csv'), index=False)
    print(f"Saved summary table to {output_dir}/summary_table.csv\n")
    
    #create figures
    print("Generating figures...")
    plot_accuracy_distributions(all_results, output_dir=output_dir)
    plot_eigenvector_visualization(all_results, output_dir=output_dir)
    

if __name__ == '__main__':
    main()
