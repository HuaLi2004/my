%% =========================================================
%  OAGL_SSG: One-step Adaptive Graph Learning with
%            Sliced Sparse Gradient 
%  =========================================================

function [Y_star, iter, obj_values] = ssg(Zn, Hn, Y, alpha, beta, gamma2, emsia)


mu1 = 1e-4;
mu2 = 1e-4;
mu_max = 1e6;
rho = 1.2;
iter = 0;
tol = 1e-6;
maxIter = 200;
obj_values = zeros(1, maxIter);

max_iter2 = 3;
fobj2 = zeros(max_iter2, 1);

nv = length(Hn);
[num, k] = size(Hn{1});
Ev = nv * (nv - 1) / 2;

e_i = zeros(1, Ev);
e_j = zeros(1, Ev);
idx = 0;
for i = 1:nv-1
    for j = i+1:nv
        idx = idx + 1;
        e_i(idx) = i;
        e_j(idx) = j;
    end
end

% ----  K  ----
K = zeros(nv, Ev);
for e = 1:Ev
    K(e_i(e), e) =  1;
    K(e_j(e), e) = -1;
end

lambdas = ones(nv, 1) * sqrt(1 / nv);
Fn_results = zeros(nv, 1);

Hv = zeros(num, k, nv);
Rv = zeros(k, k, nv);
for nv_idx = 1 : nv
    Hv(:, :, nv_idx) = Hn{nv_idx};
    Rv(:, :, nv_idx) = eye(k);
end

P = zeros(num, num, nv);
for nv_idx = 1 : nv
    P(:, :, nv_idx) = Hv(:, :, nv_idx) * Hv(:, :, nv_idx)';
end
J = zeros(num, num, Ev);
U = zeros(num, num, nv);
V = zeros(num, num, Ev);

S = ones(nv, nv) / (nv - 1);
S(1:nv+1:end) = 0;

t_Y_all = 0; t_R_all = 0; t_H_all = 0; t_P_all = 0;
t_J_all = 0; t_S_all = 0; t_lam_all = 0; t_mul_all = 0;
t_err_all = 0;


while iter < maxIter
    iter = iter + 1;
    t_iter = tic;

    % ---------- 1. update Y ----------
    t_Y = tic;
    Q = zeros(num, k);
    for nv_idx = 1 : nv
        Q = Q + lambdas(nv_idx) * Hv(:, :, nv_idx) * Rv(:, :, nv_idx);
    end
        Y = update_Y_balanced(Y, Q, num, k,emsia);

    Y_star = Y ;

    t_Y = toc(t_Y);

    % ---------- 2. update Rv ----------
    t_R = tic;
    for nv_idx = 1 : nv
        M = Hv(:, :, nv_idx)' * Y_star;
        [Um, ~, Vm] = svd(M, 'econ');
        Rv(:, :, nv_idx) = Um * Vm';
    end
    t_R = toc(t_R);

    % ---------- 3. update Hv ----------
    t_H = tic;
    for nv_idx = 1 : nv
        iter2 = 0;
        Mv = P(:, :, nv_idx) - 1 / mu1 * U(:, :, nv_idx);
        B = alpha * Zn{nv_idx} + mu1 * (Mv + Mv');

        while iter2 < max_iter2
            iter2 = iter2 + 1;
            M = B * Hv(:, :, nv_idx) + beta * lambdas(nv_idx) * Y_star * Rv(:, :, nv_idx)';
            [Um, ~, Vm] = svd(M, 'econ');
            Hv(:, :, nv_idx) = Um * Vm';
            fobj2(iter2) = trace(Hv(:, :, nv_idx)' * M);
            if iter2 > 1
                r = (fobj2(iter2) - fobj2(iter2-1)) / fobj2(iter2);
                if r < 0.1
                    break;
                end
            end
        end
    end
    t_H = toc(t_H);

    % ---------- 4. update P  ----------
    t_P = tic;
    M_inv = (mu1 * eye(nv) + mu2 * (K * K')) \ eye(nv);

    % HtH_all: n × n × nv
    HtH_all = zeros(num, num, nv);
    for nv_idx = 1 : nv
        HtH_all(:, :, nv_idx) = Hv(:, :, nv_idx) * Hv(:, :, nv_idx)';
    end

    % R1 = HtH_all + U/mu1  (n × n × nv)
    R1 = HtH_all + U / mu1;

    % R2 = J - V/mu2  (n × n × Ev)
    R2 = J - V / mu2;

    R2_2d = reshape(R2, num*num, Ev);
    R2K_2d = R2_2d * K';
    R2K = reshape(R2K_2d, num, num, nv);

    temp = mu1 * R1 + mu2 * R2K;            % n × n × nv
    temp_2d = reshape(temp, num*num, nv);
    P_2d = temp_2d * M_inv;
    P = reshape(P_2d, num, num, nv);
    t_P = toc(t_P);

    % ---------- 5. update J  ----------
    t_J = tic;

    D_P = zeros(num, num, Ev);
    for e = 1:Ev
        D_P(:, :, e) = P(:, :, e_i(e)) - P(:, :, e_j(e));
    end

    Q_all = D_P + V / mu2;

    S_vec = zeros(1, 1, Ev);
    for e = 1:Ev
        S_vec(1, 1, e) = S(e_i(e), e_j(e));
    end
    S_vec = S_vec / mu2;

    S_vec(1, 1, e) = S(e_i(e), e_j(e)) + S(e_j(e), e_i(e));
    
    J = sign(Q_all) .* max(abs(Q_all) - S_vec, 0);
    
   t_J = toc(t_J);

    % ---------- 6. update S  ----------
    t_S = tic;
    d_e = reshape(sum(sum(abs(J), 1), 2), 1, Ev);

    D = zeros(nv, nv);
    for e = 1 : Ev
        D(e_i(e), e_j(e)) = d_e(e);
        D(e_j(e), e_i(e)) = d_e(e);
    end
    S = zeros(nv, nv);
    for i = 1 : nv
        idx2 = [1:i-1, i+1:nv];
        v_j = -D(i, idx2) / (2 * gamma2);
        S(i, idx2) = EProjSimplex(v_j);
    end
    t_S = toc(t_S);

    % ---------- 7. update lambda ----------
    t_lam = tic;
    for nv_idx = 1 : nv
        Fn_results(nv_idx) = trace(Hv(:, :, nv_idx)' * Y_star * Rv(:, :, nv_idx)');
    end
    lambdas = Fn_results / norm(Fn_results);
    t_lam = toc(t_lam);


    t_mul = tic;
    U = U + mu1 * (HtH_all - P);
    V = V + mu2 * (D_P - J);
    mu1 = min(mu1 * rho, mu_max);
    mu2 = min(mu2 * rho, mu_max);
    t_mul = toc(t_mul);

    t_err = tic;
    err1 = max(abs(HtH_all(:) - P(:)));
    err2 = max(abs(D_P(:) - J(:)));
    err = max(err1, err2);
    obj_values(1, iter) = err;
    t_err = toc(t_err);

    t_Y_all   = t_Y_all   + t_Y;
    t_R_all   = t_R_all   + t_R;
    t_H_all   = t_H_all   + t_H;
    t_P_all   = t_P_all   + t_P;
    t_J_all   = t_J_all   + t_J;
    t_S_all   = t_S_all   + t_S;
    t_lam_all = t_lam_all + t_lam;
    t_mul_all = t_mul_all + t_mul;
    t_err_all = t_err_all + t_err;



    if err < tol
        break;
    end
end



end