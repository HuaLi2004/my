close all;
clear;
clc;
% 1=COIL20, 2=100Leaves, 3=3Sources, 4=CiteSeer, 5=Football_9views
index_set = [5];

for s_index = 1 : length(index_set)
    data_index = index_set(s_index);
    switch data_index
        case 1
            filename = "COIL20";
            mat_prefix = 'COIL20_per';
            data_path = 'shuju';
            num_neighbors_set = [3, 5, 5, 4];
            alphas = [1e-4, 11, 5.8e-5, 8.3e-5];
            betas = [1e-4, 1, 4.3e-6, 1e-6];
            emsias = [10, 2e-3, 3.4e-3, 4e-4];
           % num_neighbors_set = [3, 5, 5, 4];
           %  alphas = [1e-4, 11, 6e-5, 8.3e-5];
           %  betas = [1e-4, 1, 4e-6, 1e-6];
           %  emsias = [10, 2e-3, 3e-3, 4e-4];
        case 2
            filename = "100Leaves";
            mat_prefix = '100leaves_per';
            data_path = 'shuju';
            num_neighbors_set = [17, 17, 17, 17];
            alphas = [0.1, 0.1, 0.1, 0.1];
            betas = [1e-4, 1e-4, 1e-4, 1e-4];
            emsias = [0.1, 0.1, 0.1, 0.1];

        case 3
            filename = "3Sources";
            mat_prefix = '3sources3vbigRnSp_per';
            data_path = 'shuju';
            num_neighbors_set = [9, 23, 25, 22];
            alphas = [8e-4, 1e-5, 0.08, 2e-5];
            betas = [5e-4, 1e-5, 0.08, 8e-6];
            emsias = [4e-5, 1e-5, 7e-6, 2e-6];

        case 4
            filename = "CiteSeer";
            mat_prefix = 'CiteSeer_per';
            data_path = 'shuju';
            num_neighbors_set = [16, 21, 15, 15];
            alphas = [3e-4, 1e-3, 0.07, 0.6];
            betas = [1e-5, 1e-4, 1e-5, 0.02];
            emsias = [0, 7e-7, 0, 5e-7];

        case 5
            filename = "Football_9views";
            mat_prefix = 'football_9view_Per';
            data_path = 'shuju';
            num_neighbors_set = [20, 24, 20, 17];
            alphas = [0.3, 30, 27, 13];
            betas = [0.3, 1, 5, 1];
            emsias = [0, 0, 0, 0];
    end

    addpath(data_path);

    % available ratios: 1 / 0.8 / 0.6 / 0.5
    missing_raitos = [0, 0.2, 0.4, 0.5];
    ratio_suffix = {'1', '0.8', '0.6', '0.5'};
    ratio_len = length(missing_raitos);

    result_header = {'MissingRatio','k','alpha','beta','emsia','ACC','NMI','Purity','F-measure','RI','ARI','Time(s)'};
    all_result_data = [];
    best_acc_so_far = 0;
    best_row_so_far = [];

    fprintf('========== Dataset: %s start ==========\n\n', filename);

    for raito_idx = 1 : ratio_len
        missing_raito = missing_raitos(raito_idx);
        mat_file = [mat_prefix, ratio_suffix{raito_idx}, '.mat'];
        load(fullfile(data_path, mat_file));

        n = length(truelabel{1});
        nv = length(data);
        K = length(unique(truelabel{1}));
        gnd = truelabel{1};

        % Prepare multiview data
        data_views = cell(1, nv);
        for nv_idx = 1 : nv
            data_views{nv_idx} = data{nv_idx};
        end

        % Replace all-NaN columns with zeros
        for nv_idx = 1 : nv
            Xv = data_views{nv_idx};
            col_all_nan = all(isnan(Xv), 1);
            Xv(:, col_all_nan) = 0;
            data_views{nv_idx} = Xv;
        end

        data_views = normalize_multiview_data(data_views);

        % Compute number of samples per class
        class_labels = zeros(1, K);
        for idx = 1 : K
            class_labels(idx) = length(find(gnd == idx));
        end

        % Generate missing indicator matrix Mn
        Mn = cell(1, nv);
        for nv_idx = 1 : nv
            Mn{nv_idx} = ones(1, n);
            candidate_miss_idx = Im{nv_idx};
            real_miss_mask = (MissingStatus(candidate_miss_idx, nv_idx) == 0);
            real_miss_i = candidate_miss_idx(real_miss_mask);
            Mn{nv_idx}(real_miss_i) = 0;
        end

        % Optimal parameters for current missing ratio
        num_neighbors = num_neighbors_set(raito_idx);
        alpha = alphas(raito_idx);
        beta = betas(raito_idx);
        emsia = emsias(raito_idx);

        % Run algorithm and measure time
        tic;
        try
            [Z_views, H_views, Y_init] = data_preprocess(data_views, Mn, num_neighbors, K);
            [Y, iter1, ~] = ssg(Z_views, H_views, Y_init, alpha, beta, 0.01, emsia);

            counts = sum(Y, 1);
            fprintf('Class counts: %s\n', mat2str(counts));
            fprintf('Max/Min ratio: %.2f\n', max(counts)/max(min(counts),1));
            fprintf('Empty classes: %d\n', sum(counts == 0));

            time_cost = toc;
        catch ME
            fprintf('❌  Missing ratio %.1f: algorithm failed: %s\n\n', missing_raito, ME.message);
            fail_row = [missing_raito, num_neighbors, alpha, beta, emsia, 0, 0, 0, 0, 0, 0, 0];
            all_result_data = [all_result_data; fail_row];
            continue;
        end

        % Compute clustering metrics
        try
            [~ , labels] = max(Y, [], 2);
            acc = accuracy(gnd, labels);

            cluster_data = cell(1, K);
            for pos_idx = 1 : K
                cluster_data(1, pos_idx) = { gnd(labels == pos_idx)' };
            end
            [nmi, purity, fmeasure, ri, ari] = calculate_results(class_labels, cluster_data);

            % Print results
            fprintf('✅  Missing ratio: %.1f | k: %d | alpha: %.6f | beta: %.6f | emsia: %.6f\n', ...
                missing_raito, num_neighbors, alpha, beta, emsia);
            fprintf('   ACC: %.4f | NMI: %.4f | Purity: %.4f | F-measure: %.4f | RI: %.4f | ARI: %.4f | Time: %.2fs\n', ...
                acc, nmi, purity, fmeasure, ri, ari, time_cost);

            % Construct result row
            result_row = [
                missing_raito, num_neighbors, alpha, beta, emsia, ...
                roundn(acc, -4), roundn(nmi, -4), roundn(purity, -4), ...
                roundn(fmeasure, -4), roundn(ri, -4), roundn(ari, -4), ...
                roundn(time_cost, -2)
            ];

            % Update global best
            if acc > best_acc_so_far
                best_acc_so_far = acc;
                best_row_so_far = result_row;
            end

            fprintf('>>>> Current best: missing ratio=%.1f, k=%d, alpha=%.4g, beta=%.4g, emsia=%.4g | ACC=%.4f, NMI=%.4f \n\n',...
                best_row_so_far(1), best_row_so_far(2), best_row_so_far(3), ...
                best_row_so_far(4), best_row_so_far(5), best_row_so_far(6), best_row_so_far(7));

            all_result_data = [all_result_data; result_row];

        catch ME
            fprintf('❌  Missing ratio %.1f: metric calculation failed: %s\n\n', missing_raito, ME.message);
            fail_row = [missing_raito, num_neighbors, alpha, beta, emsia, 0, 0, 0, 0, 0, 0, 0];
            all_result_data = [all_result_data; fail_row];
        end
    end

    % Summary after all missing ratios
    fprintf('\n========== Dataset %s: all missing ratios completed ==========\n', filename);
    fprintf('Final best: missing ratio=%.1f, k=%d, alpha=%.4g, beta=%.4g, emsia=%.4g | ACC=%.4f, NMI=%.4f\n',...
        best_row_so_far(1), best_row_so_far(2), best_row_so_far(3), ...
        best_row_so_far(4), best_row_so_far(5), best_row_so_far(6), best_row_so_far(7));
    fprintf('\nFull result summary:\n');
    disp(array2table(all_result_data, 'VariableNames', result_header));
    fprintf('\n');
end
