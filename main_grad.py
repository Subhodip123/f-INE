import sys
import random
import numpy as np
import torch
from torch import optim
from torch.nn import CrossEntropyLoss
sys.path.append('/home/ece/Subhodip/Unlearning/influence_estimation')
from models.models import MLPNet, CustomMobileNetV2, CustomDenseNet121, CustomResNet18, CustomResNet50, CustomResNet101, CustomAlexNet, ViT
from utils.dataset import dataloader
from utils.estimation import grad_f_infl_est_train
from copy import deepcopy

torch.set_printoptions(precision=3)
if torch.cuda.is_available() == True:
    device = 'cuda'    
else:
    device = 'cpu'

print(device)
# random.seed(42)
# np.random.seed(42)
# torch.manual_seed(42)


import argparse
parser = argparse.ArgumentParser(description='Description of your script.')



# Add arguments
parser.add_argument('--dataset_name', type=str, default='mnist', help='Name of the dataset')
parser.add_argument('--model_flag', type=str, help='Model flag')
parser.add_argument('--in_channels',type=int,default=1, help='no of channels in input image')
parser.add_argument('--batch_size', type=int, default=100, help='Batch size')
parser.add_argument('--samples_per_class', type=int, default=100, help='no of samples in each class')
parser.add_argument('--num_classes', type=int, default=10, help='Number of classes')
parser.add_argument('--infl_train_class',type=int, default=3 , help='influential class in training data')
parser.add_argument('--infl_test_class',type=int, default=2 , help='influential class in test data')
parser.add_argument('--T',type=int, default=100 , help='no of observations')
parser.add_argument('--epochs',type=int, default=1 , help='epochs to run')
parser.add_argument('--random_seed',type=int, default=42 , help='random seed')
# Parse the arguments
args = parser.parse_args()

#give the proper dataset and class to unlearn
dataset_name = args.dataset_name 
modelflag = args.model_flag
in_channels = args.in_channels
batch_size = args.batch_size
samples_per_class = args.samples_per_class
num_classes = args.num_classes
infl_train_class = args.infl_train_class 
infl_test_class = args.infl_test_class
T= args.T
epochs = args.epochs
rs = args.random_seed

random.seed(rs)
np.random.seed(rs)
torch.manual_seed(rs)

with open(f'./results/class_{infl_train_class}/{modelflag}_subsample{samples_per_class}_T{T}_epochs{epochs}_grad_rs{rs}.txt', 'w') as file:
    sys.stdout = file
    all_data_train_loader, all_data_test_loader, D_minus_S_train_loader, S_train_loader, D_minus_S_test_loader, S_test_loader = dataloader(
                                                                            dataset_name=dataset_name,
                                                                            model_name=modelflag,
                                                                            infl_train_pnts=infl_train_class,
                                                                            infl_test_pnts=infl_test_class,
                                                                            train_batchsize=batch_size,
                                                                            test_batchsize=batch_size,
                                                                            samples_per_class=samples_per_class,
                                                                            )

    print('D-S trainloader size',len(D_minus_S_train_loader))
    print('S trainloader size',len(S_train_loader))
    print('D-S testloader size',len(D_minus_S_test_loader))
    print('S testloader size',len(S_test_loader))
    # lower_bound = 0.0005
    # higher_bound = 0.001
    # learning_rates = generate_learning_rates(lower_bound, higher_bound,num_rates=50)
    learning_rates=[0.0005]
    print(learning_rates)

    # learning_rates=[0.0001,0.0005,0.001,0.005]
    criterion = CrossEntropyLoss(reduction='sum')

    for lr in learning_rates:

        print(f"learning_rate:{lr}")
        
        
        if (modelflag=="mlp"):
            model = MLPNet(input_size=28*28, hidden_size=500,num_classes=num_classes).to(device)
            model_optimizer = optim.Adam(model.parameters(), lr=lr)
            model_hat = MLPNet(input_size=28*28, hidden_size=500,num_classes=num_classes).to(device)
            model_hat_optimizer = optim.Adam(model_hat.parameters(), lr=lr)
            
            
        if (modelflag=="mobinetv2"):
            model = CustomMobileNetV2(in_channels=in_channels,num_classes=num_classes).to(device)
            model_optimizer = optim.Adam(model.parameters(), lr=lr)
            model_hat = CustomMobileNetV2(in_channels=in_channels,num_classes=num_classes).to(device)
            model_hat_optimizer = optim.Adam(model_hat.parameters(), lr=lr)

        lr_list = []
        Thetas_list = []
        O_grad_list = []
        O_prime_grad_list = []
        O_hat_grad_list = []
        

        
        
        for t in range(int(T/epochs)):    ## T/epoch 

            
            
            theta, o_grad, o_prime_grad, o_hat_grad = grad_f_infl_est_train(model, model_hat,
                                                                                iteration = t, epochs=epochs, D_loader=all_data_train_loader, 
                                                                                S_loader = S_train_loader, 
                                                                                test_loader = S_test_loader, 
                                                                                criterion = criterion, optimizer = model_optimizer, 
                                                                                optimizer_hat=model_hat_optimizer, 
                                                                                device=device, scheduler=None)


            print('o_grad shape', o_grad.shape)
            print('o_prime_grad shape', o_prime_grad.shape)
            print('o_hat_grad shape', o_hat_grad.shape)
            o_grad = o_grad.reshape((1,o_grad.shape[0]))
            o_prime_grad = o_prime_grad.reshape((1,o_prime_grad.shape[0]))
            o_hat_grad = o_hat_grad.reshape((1,o_hat_grad.shape[0]))

            #accumulate the results
            lr_list.append(lr)
            Thetas_list.append(theta)
            O_grad_list.append(o_grad)
            O_prime_grad_list.append(o_prime_grad)
            O_hat_grad_list.append(o_hat_grad)

        # For O
        # O_prediction_arr = np.concatenate(O_prediction_list, axis=0)
        O_grad_arr = np.concatenate(O_grad_list, axis=0)
        np.save(f'./results/class_{infl_train_class}/O/O_subsample{samples_per_class}_T{T}_epochs{epochs}_{modelflag}_grad_rs{rs}.npy', O_grad_arr)
        print(O_grad_arr.shape)
        
        #For O_prime
        # O_prime_prediction_arr = np.concatenate(O_prime_prediction_list, axis=0)
        O_prime_grad_arr = np.concatenate(O_prime_grad_list, axis=0)
        np.save(f'./results/class_{infl_train_class}/O_prime/O_prime_subsample{samples_per_class}_T{T}_epochs{epochs}_{modelflag}_grad_rs{rs}.npy', O_prime_grad_arr)
        print(O_prime_grad_arr.shape)
        
        #For O_hat
        # O_hat_prediction_arr = np.concatenate(O_hat_prediction_list, axis=0)
        O_hat_grad_arr = np.concatenate(O_hat_grad_list, axis=0)
        np.save(f'./results/class_{infl_train_class}/O_hat/O_hat_subsample{samples_per_class}_T{T}_epochs{epochs}_{modelflag}_grad_rs{rs}.npy', O_hat_grad_arr)
        print(O_hat_grad_arr.shape)


                    