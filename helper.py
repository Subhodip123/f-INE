import numpy as np
from math import sqrt, log
from scipy.stats import norm
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
from torch.nn import functional as F


def generate_learning_rates(lower, higher, num_rates=50):
    """
    Generate a list of learning rates between a lower and higher range.

    Parameters:
    lower (float): The lower bound of the learning rates.
    higher (float): The higher bound of the learning rates.
    num_rates (int): The number of learning rates to generate. Default is 50.

    Returns:
    list: A list of learning rates.
    """
    return [lower + (higher - lower) * i / (num_rates - 1) for i in range(num_rates)]


def consistency_measure(infl_est):
    """given a list of estimated influence calculates consistency"""
    pairs = list(itertools.combinations(infl_est, 2))
    consistency_measure = 1
    for pair in pairs:
        jacc_indx = abs(pair[0]-pair[1])/abs(pair[0]+pair[1])
        consistency_measure -= jacc_indx / len(pairs)
    return consistency_measure


def generate_histograms(data_arr, data_prime_arr, bins, data_hat_arr=None, 
                        method='ratio', flag='f-INE'):
    """generate histograms as saves it"""

        
    data = np.mean(data_arr,axis=1)
    data_prime = np.mean(data_prime_arr,axis=1) 

    # O and O_prime plot
    fig, ax = plt.subplots(figsize=(14, 8))
    plt.grid(True)
    sns.set_theme(style="darkgrid")    
    sns.histplot(data, bins=bins, kde=True, color='red')
    sns.histplot(data_prime, bins=bins, kde=True, color='black')
    ax.set_ylabel('Counts/Density', fontsize=30)
    ax.set_title('Distribution: O vs. O_prime', fontsize=30)
    # ax.tick_params(axis='x', labelsize=25)
    # ax.tick_params(axis='y', labelsize=25)
    # ax.set_ylim(0.3, 1.02)
    # ax.yaxis.grid(True, linestyle='--')
    ax.legend(['red:O','black:O_prime'],loc='upper left', fontsize = 30)
    plt.show()

    if flag == 'f-INE':
        
        if method == 'ratio':
            # tilde loss plots (log-scale)
            data_tilde = np.log(np.mean(data_arr, axis=1) / np.mean(data_hat_arr, axis=1))
            data_prime_tilde = np.log(np.mean(data_prime_arr, axis=1) / np.mean(data_hat_arr, axis=1))
            
        elif method == 'diff':
            data_tilde = np.mean(data_arr, axis=1) - np.mean(data_hat_arr, axis=1)
            data_prime_tilde = np.mean(data_prime_arr, axis=1) - np.mean(data_hat_arr, axis=1)
    
    elif flag == 'retrain':
        data_tilde = np.mean(data_arr, axis=1)
        data_prime_tilde = np.mean(data_prime_arr, axis=1)

    else:
        raise ValueError("Invalid flag value. Use 'f-INE' or 'retrain'.")

    #plot O_tilde and O_prime_tilde
    fig, ax = plt.subplots(figsize=(14, 8))
    plt.grid(True)
    
    sns.set_theme(style="darkgrid")  
    sns.histplot(data_tilde, bins=bins, kde=True, color='red')
    sns.histplot(data_prime_tilde, bins=bins, kde=True, color='black')
    ax.set_ylabel('Counts/Density', fontsize=30)
    ax.set_title('Distribution: O_tilde vs. O_prime_tilde', fontsize=30)
    ax.legend(['red:O_tilde','black:O_prime_tilde'],loc='upper left', fontsize = 30)
    plt.show()

    
def get_mislabeled_fraction(self_influence_scores, mislabel_indices, fraction=0.1):
    """
    Get indices of the top fraction of self-influence scores.
    
    Parameters:
    self_influence_scores (np.ndarray): Array of self-influence scores.
    fraction (float): Fraction of indices to return based on self-influence scores.
    
    Returns:
    np.ndarray: Indices of the top fraction of self-influence scores.
    """
    num_samples = len(self_influence_scores)
    frac_to_consider = int(fraction * num_samples)
    sorted_indices = np.argsort(self_influence_scores)[::-1]
    no_mislabeled = 0
    for idx in sorted_indices[:frac_to_consider]:
        if mislabel_indices[idx]== 1:
            no_mislabeled += 1

    fraction_mislabeled = no_mislabeled / len(np.where(mislabel_indices == 1)[0])   
    return fraction_mislabeled