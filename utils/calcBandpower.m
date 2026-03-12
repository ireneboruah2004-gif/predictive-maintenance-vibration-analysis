function p = calcBandpower(sig, Fs, freqRange)
% CALCBANDPOWER  Estimate average power in a frequency band (no toolbox).
%   p = calcBandpower(sig, Fs, [fLow fHigh])
    sig = sig(:).';
    N = length(sig);
    Y = fft(sig);
    P = (abs(Y) / N).^2;          % two-sided power
    P(2:end) = 2 * P(2:end);      % single-sided
    f = (0:N-1) * (Fs / N);
    idx = (f >= freqRange(1)) & (f <= freqRange(2));
    p = sum(P(idx));
end
