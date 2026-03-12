function data = generateSyntheticData(numSamplesPerClass, Fs, duration)
% GENERATESYNTHETICDATA  Create synthetic vibration signals for three
% machine-health classes: Normal, Inner-Race Fault, Outer-Race Fault.
%
%   data = generateSyntheticData(numSamplesPerClass, Fs, duration)
%
%   Inputs
%       numSamplesPerClass - number of signals per class  (default 200)
%       Fs                 - sampling frequency in Hz     (default 12000)
%       duration           - signal length in seconds     (default 1)
%
%   Output
%       data - table with columns: Signal, Label, RMS, Kurtosis

    if nargin < 1, numSamplesPerClass = 200; end
    if nargin < 2, Fs = 12000; end
    if nargin < 3, duration = 1; end

    N = round(Fs * duration);          % samples per signal
    t = (0:N-1) / Fs;                  % time vector

    totalSamples = numSamplesPerClass * 3;
    signals  = cell(totalSamples, 1);
    labels   = strings(totalSamples, 1);
    rmsVals  = zeros(totalSamples, 1);
    kurtVals = zeros(totalSamples, 1);

    idx = 0;

    %% --- Normal condition ---
    for k = 1:numSamplesPerClass
        idx = idx + 1;
        % Shaft frequency with minor harmonics + low noise
        shaftFreq = 29.5 + 1.0 * randn;               % ~30 Hz
        sig = 0.5 * sin(2*pi*shaftFreq*t) ...
            + 0.1 * sin(2*pi*2*shaftFreq*t) ...
            + 0.3 * randn(1, N);
        signals{idx}  = sig;
        labels(idx)   = "Normal";
        rmsVals(idx)  = sqrt(mean(sig.^2));
        kurtVals(idx) = calcKurtosis(sig);
    end

    %% --- Inner-race fault ---
    bpfi = 162;   % ball-pass frequency inner race (example)
    for k = 1:numSamplesPerClass
        idx = idx + 1;
        shaftFreq = 29.5 + 1.0 * randn;
        faultFreq = bpfi + 3 * randn;
        modDepth  = 0.6 + 0.2 * rand;
        sig = 0.5 * sin(2*pi*shaftFreq*t) ...
            + modDepth * (1 + 0.8*sin(2*pi*shaftFreq*t)) ...
              .* sin(2*pi*faultFreq*t) ...
            + 0.5 * randn(1, N);
        signals{idx}  = sig;
        labels(idx)   = "InnerRaceFault";
        rmsVals(idx)  = sqrt(mean(sig.^2));
        kurtVals(idx) = calcKurtosis(sig);
    end

    %% --- Outer-race fault ---
    bpfo = 107;   % ball-pass frequency outer race (example)
    for k = 1:numSamplesPerClass
        idx = idx + 1;
        shaftFreq = 29.5 + 1.0 * randn;
        faultFreq = bpfo + 3 * randn;
        % Periodic impulses modelled as exponentially-damped sinusoid
        impulsePeriod = round(Fs / faultFreq);
        impulseSignal = zeros(1, N);
        impulseLocs = 1:impulsePeriod:N;
        for m = impulseLocs
            decayLen = min(200, N - m + 1);
            decayEnv = exp(-(0:decayLen-1) / 30);
            impulseSignal(m:m+decayLen-1) = impulseSignal(m:m+decayLen-1) ...
                + (1.5 + 0.5*rand) * decayEnv .* sin(2*pi*3500*(0:decayLen-1)/Fs);
        end
        sig = 0.5 * sin(2*pi*shaftFreq*t) + impulseSignal + 0.4 * randn(1, N);
        signals{idx}  = sig;
        labels(idx)   = "OuterRaceFault";
        rmsVals(idx)  = sqrt(mean(sig.^2));
        kurtVals(idx) = calcKurtosis(sig);
    end

    %% Build output table
    data = table(signals, categorical(labels), rmsVals, kurtVals, ...
        'VariableNames', {'Signal', 'Label', 'RMS', 'Kurtosis'});

    fprintf('Generated %d synthetic vibration signals (%d per class).\n', ...
        totalSamples, numSamplesPerClass);
end
