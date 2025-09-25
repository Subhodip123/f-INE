import numpy as np
from math import log, sqrt
from scipy.stats import norm
import matplotlib.pyplot as plt



def group_influence_cal(data_arr, data_prime_arr, data_hat_arr=None, num_partition=100, 
                  z_confid=1.96, method='ratio', metric='grad', flag='f-INE'):
    """calculate mu value of influence"""

    # data preperation
    if flag == 'f-INE':

        if method == 'ratio':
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
    
    # 2 sample t-statistic
    mean_param = np.abs(np.mean(data_tilde) - np.mean(data_prime_tilde))
    var_param = np.sqrt(np.var(data_tilde)/len(data_tilde) + np.var(data_prime_tilde)/len(data_prime_tilde))
    t_stat = mean_param/var_param
    print("tilde of losses t-satistic",t_stat)

    # calculate mean, variance, min and max of the data
    data_tilde_mean = np.mean(data_tilde)
    data_tilde_var = np.var(data_tilde)
    data_tilde_min = np.min(data_tilde)
    data_tilde_max = np.max(data_tilde)
    
    # calculate mean, variance, min and max of the data_prime
    data_prime_tilde_mean = np.mean(data_prime_tilde)
    data_prime_tilde_var = np.var(data_prime_tilde)
    data_prime_tilde_min = np.min(data_prime_tilde)
    data_prime_tilde_max = np.max(data_prime_tilde)

    # threshold range calculation
    min_thr = min(data_tilde_min, data_prime_tilde_min)
    max_thr = max(data_tilde_max, data_prime_tilde_max)
    assert min_thr <= max_thr

    # calculation of alpha and beta values
    thresholds = []
    alphas = []
    alpha_bars = []
    betas = []
    beta_bars = []
    mus = []
    mu_bars = []

    if data_tilde_mean < data_prime_tilde_mean:
        print('postive influence in case of losses')
        print('negative influence in case of gradients')

        for thr in np.linspace(min_thr+10e-5, max_thr-10e-5, num_partition):
            thresholds.append(thr)
           
            # alpha calculation
            O_pred_O = len(np.where(data_tilde < thr)[0])
            O_pred_O_prime = len(np.where(data_tilde >= thr)[0])
            alpha = O_pred_O_prime / (O_pred_O_prime + O_pred_O)
            alphas.append(alpha)

            # alpha bar calculation
            O_pred_O_bar = max(O_pred_O,10e-5)
            O_pred_O_prime_bar = max(O_pred_O_prime,10e-5)
            alpha_ratio =  log(O_pred_O_bar/O_pred_O_prime_bar) + z_confid * sqrt(1/O_pred_O_bar 
                                                                        + 1/O_pred_O_prime_bar 
                                                                        - 2/(O_pred_O_prime+O_pred_O))
            alpha_bar = 1 / (1 + alpha_ratio)
            alpha_bars.append(alpha_bar)
            
            

            # beta calculation
            O_prime_pred_O_prime = len(np.where(data_prime_tilde >= thr)[0])
            O_prime_pred_O = len(np.where(data_prime_tilde < thr)[0])
            beta = O_prime_pred_O / (O_prime_pred_O + O_prime_pred_O_prime) 
            betas.append(beta)

            # beta bar calculation
            O_prime_pred_O_bar = max(O_prime_pred_O,10e-5)
            O_prime_pred_O_prime_bar = max(O_prime_pred_O_prime,10e-5)
            beta_ratio =  log(O_prime_pred_O_prime_bar/O_prime_pred_O_bar) + z_confid * sqrt(1/O_prime_pred_O_bar 
                                                                                    + 1/O_prime_pred_O_prime_bar 
                                                                                    - 2/(O_prime_pred_O_prime+O_prime_pred_O))
            beta_bar = 1 / (1 + beta_ratio)
            beta_bars.append(beta_bar)
            
            #calculate mu values
            alpha = np.clip(alpha,a_min=10e-5,a_max=1-10e-5)
            beta = np.clip(beta,a_min=10e-5,a_max=1-10e-5)
            mu = np.abs(norm.ppf(1-alpha) - norm.ppf(beta))

            #calculate mu bar values
            alpha_bar = np.clip(alpha_bar,a_min=10e-5,a_max=1-10e-5)
            beta_bar = np.clip(beta_bar,a_min=10e-5,a_max=1-10e-5)
            mu_bar = np.abs(norm.ppf(1-alpha_bar) - norm.ppf(beta_bar))

            mus.append(mu) 
            mu_bars.append(mu_bar)

        estimated_influence = max(mus)
        estimated_influence_bar = max(mu_bars)

        if metric == 'grad':
            estimated_influence = -estimated_influence
            estimated_influence_bar = -estimated_influence_bar
        elif metric == 'loss':
            estimated_influence = estimated_influence
            estimated_influence_bar = estimated_influence_bar

    else:
        print('negative influence in case of losses')
        print('positive influence in case of gradients')

        for thr in np.linspace(min_thr+10e-5, max_thr-10e-5, num_partition):
            thresholds.append(thr)
            
            #alpha calculation
            O_pred_O = len(np.where(data_tilde >= thr)[0])
            O_pred_O_prime = len(np.where(data_tilde < thr)[0])
            alpha = O_pred_O_prime / (O_pred_O_prime + O_pred_O)
            alphas.append(alpha)

            # alpha bar calculation
            O_pred_O_bar = max(O_pred_O,10e-5)
            O_pred_O_prime_bar = max(O_pred_O_prime,10e-5)
            alpha_ratio =  log(O_pred_O_bar/O_pred_O_prime_bar) + z_confid * sqrt(1/O_pred_O_bar + 
                                                                                  1/O_pred_O_prime_bar 
                                                                          - 2/(O_pred_O_prime+O_pred_O))
            alpha_bar = 1 / (1 + alpha_ratio)
            alpha_bars.append(alpha_bar)
            
            
            #beta calculation
            O_prime_pred_O_prime = len(np.where(data_prime_tilde < thr)[0])
            O_prime_pred_O = len(np.where(data_prime_tilde >= thr)[0])
            beta = O_prime_pred_O / (O_prime_pred_O + O_prime_pred_O_prime) 
            betas.append(beta)

            # beta bar calculation
            O_prime_pred_O_bar = max(O_prime_pred_O,10e-5)
            O_prime_pred_O_prime_bar = max(O_prime_pred_O_prime,10e-5)
            beta_ratio =  log(O_prime_pred_O_prime_bar/O_prime_pred_O_bar) + z_confid * sqrt(1/O_prime_pred_O_bar 
                                                                                    + 1/O_prime_pred_O_prime_bar 
                                                                                    - 2/(O_prime_pred_O_prime+O_prime_pred_O))
            beta_bar = 1 / (1 + beta_ratio)
            beta_bars.append(beta_bar)

            #calculate mu values
            alpha = np.clip(alpha,a_min=10e-5,a_max=1-10e-5)
            beta = np.clip(beta,a_min=10e-5,a_max=1-10e-5)
            mu = np.abs(norm.ppf(1-alpha) - norm.ppf(beta))
            
            #calculate mu bar values
            alpha_bar = np.clip(alpha_bar,a_min=10e-5,a_max=1-10e-5)
            beta_bar = np.clip(beta_bar,a_min=10e-5,a_max=1-10e-5)
            mu_bar = np.abs(norm.ppf(1-alpha_bar) - norm.ppf(beta_bar))

            mus.append(mu)
            mu_bars.append(mu_bar)

        estimated_influence = max(mus)
        estimated_influence_bar = max(mu_bars)
        if metric == 'grad':
            estimated_influence = estimated_influence
            estimated_influence_bar = estimated_influence_bar   
        elif metric == 'loss':
            estimated_influence = -estimated_influence
            estimated_influence_bar = -estimated_influence_bar

    # final influence value
    print("Estimated Influence (mu):", estimated_influence)
    print("Estimated Influence (mu_bar):", estimated_influence_bar)

    #plot of mus vs thresholds
    fig, ax = plt.subplots(figsize=(14, 8))
    plt.grid(True)
    plt.plot(thresholds,mus)
    ax.set_ylabel('Estimated Influence (mu)', fontsize=30)
    ax.set_xlabel('Thresholds', fontsize=30)
    ax.set_title('Influence vs. thresholds', fontsize=30)
    plt.show()
    
    #plot of mu_bars vs thresholds
    fig, ax = plt.subplots(figsize=(14, 8))
    plt.grid(True)
    plt.plot(thresholds, mu_bars)   
    ax.set_ylabel('Estimated Influence (mu_bar)', fontsize=30)
    ax.set_xlabel('Thresholds', fontsize=30)
    ax.set_title('Influence vs. thresholds', fontsize=30)
    plt.show()

    return estimated_influence, estimated_influence_bar


def individual_influence_cal(data_arr, data_prime_arr, data_hat_arr=None, num_partition=100, 
                  z_confid=1.96, method='ratio', metric='grad'):
    """calculate mu value of influence"""

    # data preperation
    

    if method == 'ratio':
            data_tilde = np.log((data_arr / data_hat_arr))
            data_prime_tilde = np.log((data_prime_arr / data_hat_arr))
    
    elif method == 'diff':
            data_tilde = data_arr - data_hat_arr
            data_prime_tilde = data_prime_arr - data_hat_arr
    
    
    data_tilde_mean = np.mean(data_tilde, axis=0)
    data_tilde_min = np.min(data_tilde, axis=0)
    data_tilde_max = np.max(data_tilde, axis=0)
    
    
    data_prime_tilde_mean = np.mean(data_prime_tilde, axis=0)
    data_prime_tilde_min = np.min(data_prime_tilde, axis=0)
    data_prime_tilde_max = np.max(data_prime_tilde, axis=0)

    individual_influence_mu = []
    individual_influence_mu_bar = []

    for idx in range(data_arr.shape[1]):

        # threshold range calculation
        min_thr = min(data_tilde_min[idx], data_prime_tilde_min[idx])
        max_thr = max(data_tilde_max[idx], data_prime_tilde_max[idx])
        assert min_thr <= max_thr

        # calculation of alpha and beta values
        thresholds = []
        alphas = []
        alpha_bars = []
        betas = []
        beta_bars = []
        mus = []
        mu_bars = []

        if data_tilde_mean[idx] < data_prime_tilde_mean[idx]:
            print('positive influence in case of losses')
            print('negative influence in case of gradients')

            for thr in np.linspace(min_thr+10e-5, max_thr-10e-5, num_partition):
                thresholds.append(thr)

                # alpha calculation
                O_pred_O = len(np.where(data_tilde[:,idx] < thr)[0])
                O_pred_O_prime = len(np.where(data_tilde[:,idx] >= thr)[0])
                alpha = O_pred_O_prime / (O_pred_O_prime + O_pred_O)
                alphas.append(alpha)

                # calculate alpha bar
                O_pred_O_bar = max(O_pred_O,10e-5)
                O_pred_O_prime_bar = max(O_pred_O_prime,10e-5)
                alpha_ratio =  log(O_pred_O_bar/O_pred_O_prime_bar) + z_confid * sqrt(1/O_pred_O_bar 
                                                                            + 1/O_pred_O_prime_bar 
                                                                            - 2/(O_pred_O_prime+O_pred_O))
                alpha_bar = 1 / (1 + alpha_ratio)
                alpha_bars.append(alpha_bar)

                

                # beta calculation
                O_prime_pred_O_prime = len(np.where(data_prime_tilde[:,idx] >= thr)[0])
                O_prime_pred_O = len(np.where(data_prime_tilde[:,idx] < thr)[0])
                beta = O_prime_pred_O / (O_prime_pred_O + O_prime_pred_O_prime) 
                betas.append(beta)

                # calculate beta bar
                O_prime_pred_O_bar = max(O_prime_pred_O,10e-5)
                O_prime_pred_O_prime_bar = max(O_prime_pred_O_prime,10e-5)
                beta_ratio =  log(O_prime_pred_O_prime_bar/O_prime_pred_O_bar) + z_confid * sqrt(1/O_prime_pred_O_bar 
                                                                                        + 1/O_prime_pred_O_prime_bar 
                                                                                        - 2/(O_prime_pred_O_prime+O_prime_pred_O))
                beta_bar = 1 / (1 + beta_ratio)
                beta_bars.append(beta_bar)

                #calculate mu values
                alpha = np.clip(alpha,a_min=10e-5,a_max=1-10e-5)
                beta = np.clip(beta,a_min=10e-5,a_max=1-10e-5)
                mu = np.abs(norm.ppf(1-alpha) - norm.ppf(beta))
                

                #calculate mu bar values
                alpha_bar = np.clip(alpha_bar,a_min=10e-5,a_max=1-10e-5)
                beta_bar = np.clip(beta_bar,a_min=10e-5,a_max=1-10e-5)
                mu_bar = np.abs(norm.ppf(1-alpha_bar) - norm.ppf(beta_bar))

                mus.append(mu)
                mu_bars.append(mu_bar)

            estimated_influence = max(mus)
            estimated_influence_bar = max(mu_bars)
            if metric == 'grad':
                estimated_influence = -estimated_influence
                estimated_influence_bar = -estimated_influence_bar
            elif metric == 'loss':
                estimated_influence = estimated_influence
                estimated_influence_bar = estimated_influence_bar
        else:
            print('negative influence in case of losses')
            print('positive influence in case of gradients')

            for thr in np.linspace(min_thr+10e-5, max_thr-10e-5, num_partition):
                thresholds.append(thr)

                #alpha calculation
                O_pred_O = len(np.where(data_tilde[:,idx] >= thr)[0])
                O_pred_O_prime = len(np.where(data_tilde[:,idx] < thr)[0])
                alpha = O_pred_O_prime / (O_pred_O_prime + O_pred_O)
                alphas.append(alpha)

                # calculate alpha bar
                O_pred_O_bar = max(O_pred_O,10e-5)
                O_pred_O_prime_bar = max(O_pred_O_prime,10e-5)
                alpha_ratio =  log(O_pred_O_bar/O_pred_O_prime_bar) + z_confid * sqrt(1/O_pred_O_bar 
                                                                                      + 1/O_pred_O_prime_bar 
                                                                              - 2/(O_pred_O_prime+O_pred_O))
                alpha_bar = 1 / (1 + alpha_ratio)
                alpha_bars.append(alpha_bar)
                

                #beta calculation
                O_prime_pred_O_prime = len(np.where(data_prime_tilde[:,idx] < thr)[0])
                O_prime_pred_O = len(np.where(data_prime_tilde[:,idx] >= thr)[0])
                beta = O_prime_pred_O / (O_prime_pred_O + O_prime_pred_O_prime) 
                betas.append(beta)

                # calculate beta bar
                O_prime_pred_O_bar = max(O_prime_pred_O,10e-5)
                O_prime_pred_O_prime_bar = max(O_prime_pred_O_prime,10e-5)
                beta_ratio =  log(O_prime_pred_O_prime_bar/O_prime_pred_O_bar) + z_confid * sqrt(1/O_prime_pred_O_bar 
                                                                                        + 1/O_prime_pred_O_prime_bar 
                                                                                        - 2/(O_prime_pred_O_prime+O_prime_pred_O))
                beta_bar = 1 / (1 + beta_ratio)
                beta_bars.append(beta_bar)
        
                #calculate mu values
                alpha = np.clip(alpha,a_min=10e-5,a_max=1-10e-5)
                beta = np.clip(beta,a_min=10e-5,a_max=1-10e-5)
                mu = np.abs(norm.ppf(1-alpha) - norm.ppf(beta))
                

                #calculate mu bar values
                alpha_bar = np.clip(alpha_bar,a_min=10e-5,a_max=1-10e-5)
                beta_bar = np.clip(beta_bar,a_min=10e-5,a_max=1-10e-5)
                mu_bar = np.abs(norm.ppf(1-alpha_bar) - norm.ppf(beta_bar))

                mus.append(mu)   
                mu_bars.append(mu_bar)
            
            estimated_influence = max(mus)
            estimated_influence_bar = max(mu_bars)
            if metric == 'grad':
                estimated_influence = estimated_influence
                estimated_influence_bar = estimated_influence_bar   
            elif metric == 'loss':
                estimated_influence = -estimated_influence
                estimated_influence_bar = -estimated_influence_bar

        individual_influence_mu.append(estimated_influence)
        individual_influence_mu_bar.append(estimated_influence_bar)
        
    return individual_influence_mu, individual_influence_mu_bar
