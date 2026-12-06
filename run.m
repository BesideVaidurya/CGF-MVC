%the main experiment of RTGD

clear;
clc;

root = fileparts(mfilename('fullpath'));
data_path = fullfile(root, 'data');

addpath(root);
addpath(genpath(fullfile(root, 'lib')));
addpath(genpath(fullfile(root, 'utils')));

Data_list = {
%     'BBCSport.mat'
     'Mfeat.mat'
%     'BDGP_fea.mat'
%     'Scene_15.mat'
%     'CCV.mat'
%     'Hdigit.mat'
%      'NUSWIDEOBJ.mat'
};

if isempty(Data_list)
    warning('No datasets selected. Uncomment the desired entries in Data_list.');
    return;
end

for data_index = 1:numel(Data_list)
    Data_name = Data_list{data_index};
    fprintf('\nDataset: %s\n', Data_name);
    data_file = fullfile(data_path, Data_name);
    Data = load(data_file);

    % Read the multi-view feature variable.
    if isfield(Data, 'X')
        X_raw = Data.X;
    elseif isfield(Data, 'data')
        X_raw = Data.data;
    elseif isfield(Data, 'fea')
        X_raw = Data.fea;
    elseif isfield(Data, 'features')
        X_raw = Data.features;
    else
        error('No feature variable (X/data/fea/features) was found in %s.', Data_name);
    end

    if ~iscell(X_raw)
        X_raw = {X_raw};
    end

    % Read the label variable used by different datasets.
    if isfield(Data, 'Y')
        Y = Data.Y;
    elseif isfield(Data, 'y')
        Y = Data.y;
    elseif isfield(Data, 'gt')
        Y = Data.gt;
    elseif isfield(Data, 'gnd')
        Y = Data.gnd;
    elseif isfield(Data, 'label')
        Y = Data.label;
    elseif isfield(Data, 'labels')
        Y = Data.labels;
    elseif isfield(Data, 'truelabel')
        Y = Data.truelabel;
    else
        error('No label variable (Y/y/gt/gnd/label/labels/truelabel) was found in %s.', Data_name);
    end

    if iscell(Y)
        Y = Y{1};
    end
    Y = double(Y(:));

    nClus = length(unique(Y));
    nSmp = length(Y);
    nView = length(X_raw);
    nMeasure = 8;
    nRepeat = 20;
   
    seed = 2024;

   

    % train.m expects every view in samples-by-features orientation.
    X = cell(size(X_raw));
    for iView = 1:nView
        Xi = full(double(X_raw{iView}));

        if size(Xi, 1) == nSmp
            % Xi is already samples-by-features.
        elseif size(Xi, 2) == nSmp
            Xi = Xi';
        else
            error(['View %d in %s does not match the label count. ', ...
                'View size: %d-by-%d; labels: %d.'], ...
                iView, Data_name, size(Xi, 1), size(Xi, 2), nSmp);
        end

        X{iView} = NormalizeFea(Xi, 1);
    end
    
    %hyper-parament setting 
     alpha_list = [1e-5];
    lamda_list = [1e-7]; 
%       alpha_list = [1e-4];
%       lamda_list = [1e-4]; 
    
    delta_list =[0.1];
    nAnch_list = [6*nClus];
    ks_list = [10];
    eta_list = [1];
    






    exp_count = 0;
    total_experiments = length(alpha_list)*length(lamda_list) * length(delta_list) * ...
        length(nAnch_list)*length(ks_list)*length(eta_list);
    fprintf('Total number of experiments: %d\n', total_experiments);

  for alpha_index =1:numel(alpha_list)
     for lamda_index =1:numel(lamda_list)
         
            for m_index =1:numel(nAnch_list)
                for ks_index =1:numel(ks_list)
                    for delta_index = 1:numel(delta_list)
                        for eta_index = 1:numel(eta_list)
                       
                        

                            exp_count = exp_count + 1;
                            lamda = lamda_list(lamda_index);
                            alpha = alpha_list(alpha_index);
                            
                            delta = delta_list(delta_index);
                            nAnch = nAnch_list(m_index);
                            ks = min(ks_list(ks_index), nAnch-1);
                            eta = eta_list(eta_index);



                            tic;
                            YY = train(X, nClus, nAnch, ks, eta, alpha, lamda, delta);

                            time=toc;
                           
                            YY = NormalizeData(YY);
                            perf = zeros(nRepeat, nMeasure);
                            for kk = 1:nRepeat
                                Clus=litekmeans(YY', nClus, 'MaxIter', 100,'Replicates',10);
                                res = Clustering8Measure(Y, Clus);
                                if kk ==1
                                    %elapsed_time=toc;
                                end

%                                 ACC = Accuracy(Clus, gt);
%                                 [~,NMI,~] = compute_nmi(Clus, gt);
%                                 [F, P,R]=compute_f(gt, Clus);
%                                 [ARI,~,~]=RandIndex(gt, Clus);
%                                 [~,~, PUR] = purity(gt,Clus);

                                perf(kk, :) = res;

                            end
                            % Mean over 20 clustering runs
                            meanPerf = mean(perf, 1);

                            % Standard deviation over 20 clustering runs
                            stdPerf = std(perf, 0, 1);
                            fprintf('\nSetting %d/%d\n', exp_count, total_experiments);
                            
                            fprintf('\n%8s\t%8s\t%8s\t%8s\t%8s\t%8s\t%8s\n', ...
                            'alpha','lamda','m','ks','delta','eta','time');

                            fprintf('%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n', ...
                            alpha,lamda,nAnch,ks,delta,eta,time);
                            fprintf('Metrics: ACC\tNMI\tPUR\tFscore\tPre\tRecall\tAR\tEntropy\n');
                            fprintf('Mean: ');
                            fprintf('%.4f\t', meanPerf);
                            fprintf('\n');

                            fprintf('Standard deviation: ');
                            fprintf('%.4f\t', stdPerf);
                            fprintf('\n');

                            %Clus=litekmeans(YY', nClus, 'MaxIter', 100,'Replicates',10);
                            %res = ComputeECVIs(Y,Clus);
                            %res = Clustering8Measure(Y, Clus);

                            


%                             fprintf('\n%4s\t%4s\t%4s\t%4s\t%4s\t%4s\t%4s\t%4s\t%4s\n',...\
%                                 'ACC','NMI','alpha','lamda','m','ks','delta','eta','time');
% 
% 
%                             fprintf('%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\n', res(1),res(2),alpha,lamda,nAnch,ks,delta,eta,time);

                                                     
                      
                        end
                    end
                end
            end
       
     end
  end

end
