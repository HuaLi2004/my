close all;
clear;
clc;

% ===================== 数据集配置 =====================
% filename = "football_9view_Per1";
% mat_file = 'football_9view_Per1.mat';
filename = "football_9view_Per0.5";
mat_file = 'football_9view_Per0.5.mat';
data_path = 'shuju';
addpath(data_path);

% ===================== 待遍历参数列表 =====================
% 按需修改候选值即可，支持任意长度
% % per1
% num_neighbors_list = [20];
% alpha_list        = [0.3];
% beta_list         = [0.3 ];
% emsia_list        =[0];
% num_neighbors_list = [17];
% alpha_list        = [5e-4     1e-3 5e-3];
% beta_list         = [5e-5 1e-4 5e-4];
% emsia_list        =[1e-7 3e-5 5e-7 7e-7 1e-6 1e-5];

% num_neighbors_list = [5 7 9  11 13 15 17 19];
% alpha_list        = [1e-3 1e-2 5e-2 0.1 0.5 1 5 10];
% beta_list         = [1e-3 1e-2 5e-2 0.1 0.5 1 5 10];
% emsia_list        =[0];
% num_neighbors_list = [18 19 20];
% alpha_list        = [ 0.1 0.3 0.5 0.7 0.9 1 3  5 7 9 10];
% beta_list         = [ 0.001 0.003 0.005 0.007 0.009 0.1 0.3  0.5 0.7 0.9 0.1];
% emsia_list        =[0];
% num_neighbors_list = [ 19 20 21];
% alpha_list        = [ 0.1 0.2 0.3 0.4];
% beta_list         = [ 0.1 0.2 0.3 0.4];
% emsia_list        =[0];
% um_neighbors_list = [11 13 15 17 19];
% alpha_list        = [1e-5 5e-5 1e-4 5e-4 1e-3  5e-3 1e-2];
% beta_list         = [1e-5 5e-5 1e-4 5e-4 1e-3  5e-3 1e-2];
% emsia_list        =[1e-7 3e-5 5e-7 7e-7 1e-6 1e-5];

% per0.8
% num_neighbors_list = [19 20 21 22 23 24 25 ];
% alpha_list        = [ 1 5 10 15 20 25 30 35 ];
% beta_list         = [ 1 5 10 15 20 25 30 35 ];
% emsia_list        =[0];
% % per0.6
% num_neighbors_list = [20];
% alpha_list        = [27];		
% 
% beta_list         = [5 ];
% emsia_list        =[0];
% per0.6
% num_neighbors_list = [17];
% alpha_list        = [13];		
% beta_list         = [1];
% emsia_list        =[0];
num_neighbors_list = [ 15 16 17 18 19 21 ];
alpha_list        = [20:1:30 ];
beta_list         = [ 0.1:0.1:1  ];
emsia_list        =[0];
% ===================== 结果表头 =====================
result_header = {'k','alpha','beta','emsia','ACC','NMI','Purity','F-measure','RI','ARI','Time(s)'};
all_result_data = [];
best_acc_so_far = 0;
best_row_so_far = [];

fprintf('========== Dataset: %s (ratio=1.0) parameter search start ==========\n\n', filename);

% ===================== 数据加载与预处理（仅执行1次） =====================
load(fullfile(data_path, mat_file));
n = length(truelabel{1});
nv = length(data);
K = length(unique(truelabel{1}));
gnd = truelabel{1};

% 整理多视图数据
data_views = cell(1, nv);
for nv_idx = 1 : nv
    data_views{nv_idx} = data{nv_idx};
end

% 全NaN列置零
for nv_idx = 1 : nv
    Xv = data_views{nv_idx};
    col_all_nan = all(isnan(Xv), 1);
    Xv(:, col_all_nan) = 0;
    data_views{nv_idx} = Xv;
end
data_views = normalize_multiview_data(data_views);

% 计算每类样本数
class_labels = zeros(1, K);
for idx = 1 : K
    class_labels(idx) = length(find(gnd == idx));
end

% 生成缺失掩码Mn（完整数据下全1，保持接口一致）
Mn = cell(1, nv);
for nv_idx = 1 : nv
    Mn{nv_idx} = ones(1, n);
    if exist('Im','var') && exist('MissingStatus','var')
        candidate_miss_idx = Im{nv_idx};
        real_miss_mask = (MissingStatus(candidate_miss_idx, nv_idx) == 0);
        real_miss_i = candidate_miss_idx(real_miss_mask);
        Mn{nv_idx}(real_miss_i) = 0;
    end
end

% ===================== 参数网格遍历 =====================
total_runs = length(num_neighbors_list) * length(alpha_list) * length(beta_list) * length(emsia_list);
run_idx = 0;
fprintf('Total parameter combinations: %d\n\n', total_runs);

for nn_idx = 1 : length(num_neighbors_list)
    num_neighbors = num_neighbors_list(nn_idx);
    
    for a_idx = 1 : length(alpha_list)
        alpha = alpha_list(a_idx);
        
        for b_idx = 1 : length(beta_list)
            beta = beta_list(b_idx);
            
            for e_idx = 1 : length(emsia_list)
                emsia = emsia_list(e_idx);
                run_idx = run_idx + 1;
                
                fprintf('[%d/%d] Running: k=%d, alpha=%.6f, beta=%.6f, emsia=%.6f\n', ...
                    run_idx, total_runs, num_neighbors, alpha, beta, emsia);
                
                tic;
                try
                    % 构建初始图与谱嵌入（随k变化，放在循环内）
                    [Z_views, H_views, Y_init] = data_preprocess(data_views, Mn, num_neighbors, K);
                    [Y, ~, ~] = ssg(Z_views, H_views, Y_init, alpha, beta, 0.01, emsia);
                    time_cost = toc;
                catch ME
                    fprintf('   ❌  Algorithm failed: %s\n\n', ME.message);
                    fail_row = [num_neighbors, alpha, beta, emsia, 0, 0, 0, 0, 0, 0, 0];
                    all_result_data = [all_result_data; fail_row];
                    continue;
                end
                
                % 计算聚类指标
                try
                    [~ , labels] = max(Y, [], 2);
                    acc = accuracy(gnd, labels);
                    
                    cluster_data = cell(1, K);
                    for pos_idx = 1 : K
                        cluster_data(1, pos_idx) = { gnd(labels == pos_idx)' };
                    end
                    [nmi, purity, fmeasure, ri, ari] = calculate_results(class_labels, cluster_data);
                    
                    % 整理结果行
                    result_row = [
                        num_neighbors, alpha, beta, emsia, ...
                        roundn(acc, -4), roundn(nmi, -4), roundn(purity, -4), ...
                        roundn(fmeasure, -4), roundn(ri, -4), roundn(ari, -4), ...
                        roundn(time_cost, -2)
                    ];
                    
                    % 更新全局最优
                    if acc > best_acc_so_far
                        best_acc_so_far = acc;
                        best_row_so_far = result_row;
                    end
                    
                    fprintf('   ✅  ACC: %.4f | NMI: %.4f | Time: %.2fs | Best ACC: %.4f\n', ...
                        acc, nmi, time_cost, best_acc_so_far);
                    
                    all_result_data = [all_result_data; result_row];
                    
                catch ME
                    fprintf('   ❌  Metric calculation failed: %s\n\n', ME.message);
                    fail_row = [num_neighbors, alpha, beta, emsia, 0, 0, 0, 0, 0, 0, 0];
                    all_result_data = [all_result_data; fail_row];
                end
            end
        end
    end
end

% ===================== 最终汇总 =====================
fprintf('\n========== Parameter search completed ==========\n');
fprintf('Best result: k=%d, alpha=%.4g, beta=%.4g, emsia=%.4g | ACC=%.4f, NMI=%.4f\n',...
    best_row_so_far(1), best_row_so_far(2), best_row_so_far(3), ...
    best_row_so_far(4), best_row_so_far(5), best_row_so_far(6));

fprintf('\nFull result table:\n');
disp(array2table(all_result_data, 'VariableNames', result_header));
fprintf('\n');
