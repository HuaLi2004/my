% function Y = update_Y_balanced(Y, Q, num_sample, num_cluster, eta)

% capacity = num_sample / num_cluster;
% counts   = sum(Y, 1);                       
% Q_bal    = Q - eta * (counts - capacity);      
% [~, labels] = max(Q_bal, [], 2);
% Y = full(sparse(1:num_sample, labels, 1, num_sample, num_cluster));
% end
function Y = update_Y_balanced(Y, Q, num_sample, num_cluster, eta)
capacity = num_sample / num_cluster;                    
for i = 1 : num_sample                                  
    counts = sum(Y, 1);                                 
    current_m = find(Y(i,:) == 1);                      
    counts(current_m) = counts(current_m) - 1;          
    q_bal_i = Q(i,:) - eta * (counts - capacity);       
    [~, r] = max(q_bal_i);                              
    Y(i,:) = 0;                                         %
    Y(i,r) = 1;                                         
end
end