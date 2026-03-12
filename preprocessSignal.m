function sigOut = preprocessSignal(sigIn, Fs)
% PREPROCESSSIGNAL  Band-pass filter and normalize a vibration signal.
%
%   sigOut = preprocessSignal(sigIn, Fs)
%
%   Steps
%       1. Remove DC offset
%       2. Band-pass Butterworth filter  (500 – 5000 Hz)
%       3. Z-score normalization
%
%   Inputs
%       sigIn  - 1-by-N raw vibration signal
%       Fs     - sampling frequency (Hz)
%
%   Output
%       sigOut - preprocessed signal (same length)

    if nargin < 2, Fs = 12000; end

    % 1. Remove DC offset
    sig = sigIn(:).';          % ensure row vector
    sig = sig - mean(sig);

    % 2. Band-pass filter (500 Hz – 5000 Hz)
    try
        % Use Signal Processing Toolbox if available
        nyq = Fs / 2;
        [b, a] = butter(4, [500 5000] / nyq, 'bandpass');
        sig = filtfilt(b, a, sig);
    catch
        % Fallback: FFT-based brick-wall band-pass filter
        N = length(sig);
        Y = fft(sig);
        f = (0:N-1) * (Fs / N);
        mask = (f >= 500 & f <= 5000) | (f >= Fs-5000 & f <= Fs-500);
        Y(~mask) = 0;
        sig = real(ifft(Y));
    end

    % 3. Z-score normalization
    sig = (sig - mean(sig)) / (std(sig) + eps);

    sigOut = sig;
end
