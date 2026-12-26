% function [data_views] = normalize_multiview_data(data_views)
% % data_views{1}: each column of data_views{1} represents a sample
% 
% nv = size(data_views, 2);
% % num_sample = size(data_views{1}, 2);
% for i = 1 : nv
% %     for  j = 1 : num_sample
% %         std_vaule = std(data_views{i}(:, j));
% %         if std_vaule < eps
% %             std_vaule = eps;
% %         end
% %         data_views{i}(:, j) = (data_views{i}(:, j) - mean(data_views{i}(:, j)))/std_vaule;
% %     end   
%     data_views{i} = normc(data_views{i});
% end


function [data_views] = normalize_multiview_data(data_views)
% data_views{1}: each column of data_views{1} represents a sample
nv = size(data_views, 2);

for i = 1 : nv
    X = data_views{i};
    [dim, n] = size(X);
    X_norm = zeros(size(X));

    % 遍历每一列（每个样本）
    for j = 1:n
        col = X(:,j);
        norm_val = norm(col,2);
        if norm_val > eps
            % 非全零列：执行L2归一化
            X_norm(:,j) = col / norm_val;
        else
            % 全零列：保持原样，不做归一化
            X_norm(:,j) = col;
        end
    end
    data_views{i} = X_norm;
end
end
