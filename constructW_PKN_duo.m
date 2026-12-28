function W = constructW_PKN_duo(X, k, dist_type, issymmetric)
% constructW_PKN: Probabilistic KNN affinity matrix with multiple distance metrics
% X: each column is a data point  (dim × n)
% k: number of neighbors
% issymmetric: if 1, set W = (W+W')/2 to ensure symmetry
% dist_type: distance metric options:
%   'sqeuclidean'   - Squared Euclidean (original default)
%   'euclidean'     - L2 Euclidean distance
%   'l1' / 'manhattan' - L1 Manhattan distance
%   'chebyshev'     - Chebyshev distance
%   'cosine'        - Cosine distance (1 - cosine similarity)
%   'correlation'   - Pearson correlation distance (1 - rho)

if nargin < 4
    dist_type = 'sqeuclidean';
% dist_type = 'euclidean';
end
if nargin < 3
    issymmetric = 1;
end
if nargin < 2
    k = 5;
end

[dim, n] = size(X);
D = calc_distance_matrix(X, X, dist_type);
[dumb, idx] = sort(D, 2); % sort each row in ascending order
W = zeros(n);

for i = 1:n
    id = idx(i,2:k+2);
    di = D(i, id);
    diff_val = di(k+1) - mean(di(1:k));
    denominator = max(diff_val, 0) + eps;
    W(i, id) = (di(k+1) - di) / denominator;
end

if issymmetric == 1
    W = (W + W') / 2;
end
end

% ===================== Distance subfunction =====================
function d = calc_distance_matrix(a, b, dist_type)
% a: d × n1, b: d × n2, each column is a sample

switch lower(dist_type)
    case 'sqeuclidean'
        % Squared Euclidean, same as original L2_distance_1
        aa = sum(a .* a, 1);
        bb = sum(b .* b, 1);
        ab = a' * b;
        d = repmat(aa', [1 size(bb,2)]) + repmat(bb, [size(aa,2) 1]) - 2 * ab;
        d = real(d);
        d = max(d, 0);

    case 'euclidean'
        % L2 Euclidean distance
        aa = sum(a .* a, 1);
        bb = sum(b .* b, 1);
        ab = a' * b;
        d = repmat(aa', [1 size(bb,2)]) + repmat(bb, [size(aa,2) 1]) - 2 * ab;
        d = real(d);
        d = max(d, 0);
        d = sqrt(d);

    case {'l1','manhattan'}
        % L1 Manhattan distance |x-y|
        n1 = size(a,2); n2 = size(b,2);
        d = zeros(n1, n2);
        for i = 1:n1
            d(i,:) = sum(abs(a(:,i)-b),1);
        end

    case 'chebyshev'
        % Chebyshev distance max(|x-y|)
        n1 = size(a,2); n2 = size(b,2);
        d = zeros(n1, n2);
        for i = 1:n1
            d(i,:) = max(abs(a(:,i)-b),[],1);
        end

    case 'cosine'
        % Cosine distance = 1 - (x'y)/(||x|| ||y||)
        norm_a = sqrt(sum(a.*a,1)) + eps;
        norm_b = sqrt(sum(b.*b,1)) + eps;
        a_n = a ./ norm_a;
        b_n = b ./ norm_b;
        cos_sim = a_n' * b_n;
        d = 1 - cos_sim;
        d = max(d, 0);

    case 'correlation'
        % Pearson correlation distance = 1 - rho
        a_centered = a - mean(a,1);
        b_centered = b - mean(b,1);
        norm_a = sqrt(sum(a_centered .* a_centered,1)) + eps;
        norm_b = sqrt(sum(b_centered .* b_centered,1)) + eps;
        a_n = a_centered ./ norm_a;
        b_n = b_centered ./ norm_b;
        rho = a_n' * b_n;
        d = 1 - rho;
        d = max(d, 0);

    otherwise
        error('Unsupported distance type!');
end
end
