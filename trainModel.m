function [trainedModel, trainAccuracy] = trainModel(featureTable, k)
% TRAINMODEL  Train a k-NN classifier on the extracted feature table.
%   No toolboxes required — uses a custom implementation.
%
%   [trainedModel, trainAccuracy] = trainModel(featureTable, k)
%
%   Inputs
%       featureTable - table with numeric features + Label column
%       k            - number of neighbours (default 5)
%
%   Outputs
%       trainedModel  - struct with training data and parameters
%       trainAccuracy - resubstitution accuracy on the training set

    if nargin < 2, k = 5; end

    X = table2array(featureTable(:, 1:end-1));
    Y = featureTable.Label;

    % Standardise features
    mu    = mean(X, 1);
    sigma = std(X, 0, 1);
    Xs    = (X - mu) ./ (sigma + eps);

    % Build model struct
    trainedModel.type       = 'knn';
    trainedModel.X          = Xs;
    trainedModel.Y          = Y;
    trainedModel.k          = k;
    trainedModel.mu         = mu;
    trainedModel.sigma      = sigma;
    trainedModel.classNames = categories(Y);

    % Resubstitution accuracy (leave-one-out style for training set)
    predLabels = knnPredict(trainedModel, X);
    trainAccuracy = sum(predLabels == Y) / numel(Y) * 100;

    fprintf('Model: k-NN (k=%d) | Training accuracy: %.2f%%\n', k, trainAccuracy);
end
