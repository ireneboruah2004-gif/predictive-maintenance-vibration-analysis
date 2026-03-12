function model = buildDecisionTree(X, Y, classNames, maxDepth)
% BUILDDECISIONTREE  Train a simple CART decision tree (no toolbox).
%
%   model = buildDecisionTree(X, Y, classNames, maxDepth)
%
%   Uses Gini impurity to find optimal splits. Returns a struct array tree.

    if nargin < 4, maxDepth = 10; end

    model.classNames = classNames;
    model.tree = struct('featureIdx', {}, 'threshold', {}, ...
                        'leftChild', {}, 'rightChild', {}, 'classIdx', {});

    % Encode Y as numeric class indices
    Yidx = zeros(size(Y));
    for c = 1:numel(classNames)
        Yidx(Y == classNames{c}) = c;
    end

    % Recursively build tree
    model.tree = growTree(model.tree, X, Yidx, numel(classNames), 1, maxDepth);
end

function tree = growTree(tree, X, Yidx, nClasses, depth, maxDepth)
    nodeIdx = numel(tree) + 1;

    % Default leaf node
    tree(nodeIdx).featureIdx = 0;
    tree(nodeIdx).threshold  = 0;
    tree(nodeIdx).leftChild  = 0;
    tree(nodeIdx).rightChild = 0;

    % Majority class
    counts = histcounts(Yidx, 1:nClasses+1);
    [~, tree(nodeIdx).classIdx] = max(counts);

    % Stop conditions
    if depth >= maxDepth || numel(unique(Yidx)) == 1 || size(X,1) < 5
        return;
    end

    % Find best split (Gini impurity)
    bestGini = inf;
    bestFeat = 0;
    bestThresh = 0;
    nFeatures = size(X, 2);
    nSamples  = size(X, 1);

    for f = 1:nFeatures
        vals = unique(X(:, f));
        if numel(vals) > 20
            vals = linspace(min(vals), max(vals), 20);
        end
        for v = 1:numel(vals)-1
            thresh = (vals(v) + vals(v+1)) / 2;
            leftMask  = X(:, f) <= thresh;
            rightMask = ~leftMask;

            nL = sum(leftMask);
            nR = sum(rightMask);
            if nL < 2 || nR < 2, continue; end

            giniL = 1 - sum((histcounts(Yidx(leftMask), 1:nClasses+1) / nL).^2);
            giniR = 1 - sum((histcounts(Yidx(rightMask), 1:nClasses+1) / nR).^2);
            gini  = (nL * giniL + nR * giniR) / nSamples;

            if gini < bestGini
                bestGini   = gini;
                bestFeat   = f;
                bestThresh = thresh;
            end
        end
    end

    % If no useful split found, keep as leaf
    if bestFeat == 0
        return;
    end

    % Split node
    tree(nodeIdx).featureIdx = bestFeat;
    tree(nodeIdx).threshold  = bestThresh;

    leftMask  = X(:, bestFeat) <= bestThresh;
    rightMask = ~leftMask;

    % Grow left subtree
    tree(nodeIdx).leftChild = numel(tree) + 1;
    tree = growTree(tree, X(leftMask,:), Yidx(leftMask), nClasses, depth+1, maxDepth);

    % Grow right subtree
    tree(nodeIdx).rightChild = numel(tree) + 1;
    tree = growTree(tree, X(rightMask,:), Yidx(rightMask), nClasses, depth+1, maxDepth);
end
