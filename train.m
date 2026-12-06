function [Q,history] = train(X, nClus, nAnch, ks, eta,alpha, lamda,delta)
nView = length(X);
nSmp = size(X{1},1);

%% ============================ Initialization ============================
[FZ,~] = Construct_graph(X, nClus, nAnch, ks, eta);
for v = 1:nView
    Z_E{v}=zeros(nSmp,nAnch);
    G{v}=zeros(nSmp,nAnch);
    C{v}=zeros(nAnch,nClus);
    W{v}=zeros(nSmp,nAnch);
    M{v}=zeros(nSmp,nAnch);  
    E{v}=zeros(nSmp,nAnch); 
end
Q=zeros(nClus,nSmp);

y = zeros(nSmp*nAnch*nView,1);
j = zeros(nSmp*nAnch*nView,1); 
XSize = [nSmp, nAnch, nView]; 

%% Optimization controling
iter = 1; iterMax = 60; epson = 1e-6; is_conv = 0;
mu = 10e-5; muMax = 10e10; muPho = 1.6;
rho = 0.0001; rhoMax = 10e12; rhoPho =1.6;
history = struct();
history.conv_lossZ_G = [];
history.conv_lossZ_F = [];

%% ============================ RTGD Optimization =======================
while(is_conv == 0)
%% ============================== Upadate Z_E{v} =============================
   Ehat=[];
    for v =1:nView
        tmp = 2*alpha*Q'*C{v}'+mu*G{v}-W{v}+rho*FZ{v}+M{v}-rho*E{v};
        Z_E{v}= tmp/(2*alpha+mu+rho);
%         for i = 1:size(Z_E{v}, 1)
%             Z_E{v}(i,:) = EProjSimplex_new(Z_E{v}(i,:));
%         end
        Ehat=[Ehat, FZ{v}-Z_E{v}+ M{v}/rho];
    end

    %% ============================= Upadate E^k M==============================
    Ehat=Ehat';
    [Ehat_s] = solve_l1l2(Ehat, lamda/rho);
    E{1} =  Ehat_s(1:nAnch,:)';
    M{1} = M{1} + rho*(FZ{1}-Z_E{1} -E{1});
    for v=2:nView
       E{v} = Ehat_s(nAnch*(v-1)+1:nAnch*v,:)';
       M{v} = M{v} + rho*(FZ{v}-Z_E{v}- E{v});
    end
%% ============================== Upadate Y =============================
%避免与数据集中的Y重复，这里用Q代替论文里的Y
    tmp_Y=0;
    for v =1:nView
       tmp_Y=tmp_Y+C{v}'*Z_E{v}';
    end
    tmp_Y = tmp_Y / nView;
    %Q=tmp_Y;
    for i = 1:size(tmp_Y, 2)
        Q(:,i) = EProjSimplex_new(tmp_Y(:,i));
    end

%% ============================== Upadate C{v} =============================
    for v =1:nView
        C_tmp=alpha*Z_E{v}'*Q';
        [U, S, V] = svd(C_tmp,'econ');
        C{v}=U * V';
    end


%% ============================= Upadate G^k ==============================
    Z_E_tensor = cat(3, Z_E{:,:});
    W_tensor=cat(3, W{:,:});
    G_tensor = solve_G(Z_E_tensor + 1/mu*W_tensor, mu, XSize, delta,'ETR');
    G_tensor = reshape(G_tensor, XSize);
    for v=1:nView
        G{v}=G_tensor(:,:,v);
    end


   
%% ============================== Upadate auxiliary variables W ===============================
    for v=1:nView
        W{v}=W{v}+mu*(Z_E{v}-G{v});   
    end
    
    mu=min(mu*muPho,muMax);
    rho=min(rho*rhoPho,rhoMax);
%% ====================== Checking Coverge Condition ======================
    max_lossZ_G=0;
    max_lossZ_F=0;
    is_conv = 1;
    for v=1:nView
        lossZ_G = norm(Z_E{v}-G{v},inf);
        if (lossZ_G > epson)
            is_conv = 0;
            max_lossZ_G=max(max_lossZ_G,lossZ_G);
        end
        lossZ_F = norm(FZ{v}-Z_E{v}-E{v},inf);
        if (lossZ_F > epson)
            is_conv = 0;
            max_lossZ_F= max(max_lossZ_F, lossZ_F);
        end
    end
    history.conv_lossZ_G(end+1) = max_lossZ_G;
    history.conv_lossZ_F(end+1) = max_lossZ_F;
    if (iter>iterMax)
        is_conv  = 1;
    end
    if mod(iter, 10) == 0
        fprintf('iter: %d  ', iter);
    end
    iter = iter + 1;

end

end



