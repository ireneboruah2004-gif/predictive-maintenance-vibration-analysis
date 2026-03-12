function result = predictCondition(trainedModel, newSignal, Fs)
% PREDICTCONDITION  Predict the health condition of a machine from a
% single new vibration signal using the trained model.
%
%   result = predictCondition(trainedModel, newSignal, Fs)
%
%   Inputs
%       trainedModel - compact classification model (from trainModel)
%       newSignal    - 1-by-N vibration signal (raw)
%       Fs           - sampling frequency (Hz), default 12000
%
%   Output
%       result - struct with fields:
%           .label       - predicted class (categorical)
%           .scores      - posterior scores for each class
%           .features    - extracted feature vector

    if nargin < 3, Fs = 12000; end

    % Wrap the signal in a table so extractFeatures can process it
    tmpData = table({newSignal}, categorical("Unknown"), 0, 0, ...
        'VariableNames', {'Signal','Label','RMS','Kurtosis'});

    feats = extractFeatures(tmpData, Fs);
    X     = table2array(feats(:, 1:end-1));

    [predLabel, scores] = knnPredict(trainedModel, X);

    result.label    = predLabel;
    result.scores   = scores;
    result.features = X;

    fprintf('Predicted condition: %s\n', string(predLabel));
end
