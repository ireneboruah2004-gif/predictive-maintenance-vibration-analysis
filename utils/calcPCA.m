function [coeff, score, explained] = calcPCA(X)
% CALCPCA  Principal Component Analysis without Statistics Toolbox.
%   [coeff, score, explained] = calcPCA(X)
    mu = mean(X, 1);
    Xc = X - mu;
    [~, S, V] = svd(Xc, 'econ');
    coeff = V;
    score = Xc * V;
    latent = (diag(S).^2) / (size(X,1) - 1);
    explained = latent / sum(latent) * 100;
end
