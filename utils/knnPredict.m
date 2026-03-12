function [labels, scores] = knnPredict(model, X)
% KNNPREDICT  Predict class labels using a k-NN model struct.
%
%   [labels, scores] = knnPredict(model, X)
%
%   model fields: .X, .Y, .k, .mu, .sigma, .classNames

    % Standardise using training statistics
    Xs = (X - model.mu) ./ (model.sigma + eps);

    nTest    = size(Xs, 1);
    nClasses = numel(model.classNames);
    scores   = zeros(nTest, nClasses);
    predIdx  = zeros(nTest, 1);

    for i = 1:nTest
        % Euclidean distance to every training sample
        diff = model.X - Xs(i, :);
        dists = sqrt(sum(diff.^2, 2));

        [~, sortIdx] = sort(dists, 'ascend');
        neighbours = model.Y(sortIdx(1:model.k));

        % Vote count per class
        for c = 1:nClasses
            scores(i, c) = sum(neighbours == model.classNames(c));
        end
        [~, predIdx(i)] = max(scores(i, :));
    end

    labels = model.classNames(predIdx);
    scores = scores ./ model.k;   % normalise to [0,1]
end
