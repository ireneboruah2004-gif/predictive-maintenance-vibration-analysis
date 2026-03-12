function k = calcKurtosis(x)
% CALCKURTOSIS  Compute kurtosis without Statistics Toolbox.
%   k = calcKurtosis(x) returns the standard kurtosis (3 for Gaussian).
    x = x(:);
    n  = length(x);
    mu = mean(x);
    m2 = sum((x - mu).^2) / n;
    m4 = sum((x - mu).^4) / n;
    k  = m4 / (m2^2 + eps);
end
