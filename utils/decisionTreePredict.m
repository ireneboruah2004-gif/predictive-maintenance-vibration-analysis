function [labels, scores] = decisionTreePredict(model, X)
% DECISIONTREEPREDICT  Predict using a manually-built decision tree.
%
%   [labels, scores] = decisionTreePredict(model, X)

    nTest    = size(X, 1);
    nClasses = numel(model.classNames);
    scores   = zeros(nTest, nClasses);
    predIdx  = zeros(nTest, 1);

    for i = 1:nTest
        nodeIdx = 1;  % start at root
        while model.tree(nodeIdx).featureIdx ~= 0   % not a leaf
            if X(i, model.tree(nodeIdx).featureIdx) <= model.tree(nodeIdx).threshold
                nodeIdx = model.tree(nodeIdx).leftChild;
            else
                nodeIdx = model.tree(nodeIdx).rightChild;
            end
        end
        predIdx(i) = model.tree(nodeIdx).classIdx;
        scores(i, predIdx(i)) = 1;
    end

    labels = model.classNames(predIdx);
end
