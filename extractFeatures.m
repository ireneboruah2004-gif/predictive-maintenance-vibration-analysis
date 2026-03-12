function featureTable = extractFeatures(data, Fs)
% EXTRACTFEATURES  Compute time-domain and frequency-domain features from
% vibration signals stored in the data table.
%
%   featureTable = extractFeatures(data, Fs)
%
%   Inputs
%       data  - table with columns Signal (cell) and Label (categorical)
%       Fs    - sampling frequency (Hz), default 12000
%
%   Output
%       featureTable - table with 14 features + Label column

    if nargin < 2, Fs = 12000; end

    numSignals = height(data);

    % Pre-allocate feature arrays
    feat_RMS       = zeros(numSignals, 1);
    feat_Peak      = zeros(numSignals, 1);
    feat_CrestF    = zeros(numSignals, 1);
    feat_Kurtosis  = zeros(numSignals, 1);
    feat_Skewness  = zeros(numSignals, 1);
    feat_StdDev    = zeros(numSignals, 1);
    feat_ShapeF    = zeros(numSignals, 1);
    feat_ImpulseF  = zeros(numSignals, 1);
    feat_MeanFreq  = zeros(numSignals, 1);
    feat_MedianFreq= zeros(numSignals, 1);
    feat_BandPower = zeros(numSignals, 1);
    feat_SpecKurt  = zeros(numSignals, 1);
    feat_PeakFreq  = zeros(numSignals, 1);
    feat_Entropy   = zeros(numSignals, 1);

    for i = 1:numSignals
        sig = preprocessSignal(data.Signal{i}, Fs);
        N   = length(sig);

        %% ---- Time-domain features ----
        feat_RMS(i)      = sqrt(mean(sig.^2));
        feat_Peak(i)     = max(abs(sig));
        feat_CrestF(i)   = feat_Peak(i) / (feat_RMS(i) + eps);
        feat_Kurtosis(i) = calcKurtosis(sig);
        feat_Skewness(i) = calcSkewness(sig);
        feat_StdDev(i)   = std(sig);

        meanAbs = mean(abs(sig));
        feat_ShapeF(i)   = feat_RMS(i) / (meanAbs + eps);
        feat_ImpulseF(i) = feat_Peak(i) / (meanAbs + eps);

        %% ---- Frequency-domain features ----
        Y      = fft(sig);
        P2     = abs(Y / N);
        P1     = P2(1:floor(N/2)+1);
        P1(2:end-1) = 2 * P1(2:end-1);
        f      = Fs * (0:floor(N/2)) / N;

        % Normalize power spectrum to form a probability distribution
        psd = P1.^2;
        psdNorm = psd / (sum(psd) + eps);

        feat_MeanFreq(i)   = sum(f .* psdNorm);
        cumPsd             = cumsum(psdNorm);
        [~, medIdx]        = min(abs(cumPsd - 0.5));
        feat_MedianFreq(i) = f(medIdx);

        feat_BandPower(i)  = calcBandpower(sig, Fs, [500 5000]);
        feat_SpecKurt(i)   = calcKurtosis(P1);

        [~, pkIdx]         = max(P1);
        feat_PeakFreq(i)   = f(pkIdx);

        % Spectral entropy
        psdNorm(psdNorm == 0) = eps;
        feat_Entropy(i) = -sum(psdNorm .* log2(psdNorm));
    end

    featureTable = table( ...
        feat_RMS, feat_Peak, feat_CrestF, feat_Kurtosis, feat_Skewness, ...
        feat_StdDev, feat_ShapeF, feat_ImpulseF, ...
        feat_MeanFreq, feat_MedianFreq, feat_BandPower, feat_SpecKurt, ...
        feat_PeakFreq, feat_Entropy, ...
        data.Label, ...
        'VariableNames', { ...
            'RMS','Peak','CrestFactor','Kurtosis','Skewness', ...
            'StdDev','ShapeFactor','ImpulseFactor', ...
            'MeanFreq','MedianFreq','BandPower','SpectralKurtosis', ...
            'PeakFreq','SpectralEntropy', ...
            'Label'});

    fprintf('Extracted %d features from %d signals.\n', ...
        width(featureTable)-1, numSignals);
end
