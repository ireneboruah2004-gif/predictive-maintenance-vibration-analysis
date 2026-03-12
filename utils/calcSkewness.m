function s = calcSkewness(x)
% CALCSKEWNESS  Compute skewness without Statistics Toolbox.
    x = x(:);
    n  = length(x);
    mu = mean(x);
    m2 = sum((x - mu).^2) / n;
    m3 = sum((x - mu).^3) / n;
    s  = m3 / (m2^1.5 + eps);
end
