function evaluateModel(trainedModel, featureTable, savePath)
% EVALUATEMODEL  Evaluate the trained k-NN classifier using k-fold cross
% validation and generate diagnostic plots.  No toolboxes required.
%
%   evaluateModel(trainedModel, featureTable, savePath)

    if nargin < 3, savePath = 'results'; end
    if ~isfolder(savePath), mkdir(savePath); end

    X = table2array(featureTable(:, 1:end-1));
    Y = featureTable.Label;
    classNames = categories(Y);
    numClasses = numel(classNames);
    nSamples   = size(X, 1);

    %% 1. Manual 5-fold cross-validation
    K = 5;
    k_nn = trainedModel.k;   % number of neighbours
    cvPred = Y;               % pre-allocate with correct type
    indices = randperm(nSamples);
    foldSize = floor(nSamples / K);

    for fold = 1:K
        if fold < K
            testIdx  = indices((fold-1)*foldSize+1 : fold*foldSize);
        else
            testIdx  = indices((fold-1)*foldSize+1 : end);
        end
        trainIdx = setdiff(indices, testIdx);

        Xtr = X(trainIdx, :);
        Ytr = Y(trainIdx);
        Xte = X(testIdx, :);

        % Build fold model
        mu_f    = mean(Xtr, 1);
        sigma_f = std(Xtr, 0, 1);
        foldModel.X          = (Xtr - mu_f) ./ (sigma_f + eps);
        foldModel.Y          = Ytr;
        foldModel.k          = k_nn;
        foldModel.mu         = mu_f;
        foldModel.sigma      = sigma_f;
        foldModel.classNames = classNames;

        cvPred(testIdx) = knnPredict(foldModel, Xte);
    end

    cvAcc = sum(cvPred == Y) / nSamples * 100;
    fprintf('5-Fold Cross-Validation Accuracy: %.2f%%\n', cvAcc);

    %% 2. Build confusion matrix manually
    C = zeros(numClasses);
    for i = 1:nSamples
        trueIdx = find(classNames == string(Y(i)));
        predIdx = find(classNames == string(cvPred(i)));
        C(trueIdx, predIdx) = C(trueIdx, predIdx) + 1;
    end

    %% 3. Plot confusion matrix as a heatmap
    fig1 = figure('Name', 'Confusion Matrix', 'Visible', 'off');
    imagesc(C);
    colorbar;
    colormap(flipud(hot));
    set(gca, 'XTick', 1:numClasses, 'XTickLabel', classNames, ...
             'YTick', 1:numClasses, 'YTickLabel', classNames);
    xlabel('Predicted'); ylabel('True');
    title(sprintf('Confusion Matrix  (CV Acc = %.1f%%)', cvAcc));
    % Annotate cells with counts
    for r = 1:numClasses
        for c = 1:numClasses
            text(c, r, num2str(C(r,c)), 'HorizontalAlignment', 'center', ...
                'FontWeight', 'bold', 'FontSize', 12);
        end
    end
    saveas(fig1, fullfile(savePath, 'confusion_matrix.png'));
    fprintf('Saved confusion_matrix.png\n');

    %% 4. PCA scatter (manual SVD)
    fig2 = figure('Name', 'PCA Scatter', 'Visible', 'off');
    [~, score, explained] = calcPCA(X);
    colours = lines(numClasses);
    hold on;
    for c = 1:numClasses
        mask = Y == classNames{c};
        scatter(score(mask,1), score(mask,2), 30, colours(c,:), 'filled', ...
                'DisplayName', classNames{c});
    end
    hold off;
    xlabel(sprintf('PC1 (%.1f%%)', explained(1)));
    ylabel(sprintf('PC2 (%.1f%%)', explained(2)));
    title('Feature Space — First Two Principal Components');
    legend('Location', 'best');
    grid on;
    saveas(fig2, fullfile(savePath, 'pca_scatter.png'));
    fprintf('Saved pca_scatter.png\n');

    %% 5. Per-class precision, recall, F1
    precision = zeros(numClasses,1);
    recall    = zeros(numClasses,1);
    f1score   = zeros(numClasses,1);
    for c = 1:numClasses
        tp = C(c,c);
        fp = sum(C(:,c)) - tp;
        fn = sum(C(c,:)) - tp;
        precision(c) = tp / (tp + fp + eps);
        recall(c)    = tp / (tp + fn + eps);
        f1score(c)   = 2*precision(c)*recall(c) / (precision(c)+recall(c)+eps);
    end
    metricsTable = table(classNames, precision, recall, f1score, ...
        'VariableNames', {'Class','Precision','Recall','F1Score'});
    disp(metricsTable);
    writetable(metricsTable, fullfile(savePath, 'classification_metrics.csv'));
    fprintf('Saved classification_metrics.csv\n');

    %% 6. Bar chart of top-3 features by variance (replaces boxplot)
    featureNames = featureTable.Properties.VariableNames(1:end-1);
    variances = var(X);
    [~, topIdx] = sort(variances, 'descend');
    topIdx = topIdx(1:min(3, numel(topIdx)));

    fig3 = figure('Name', 'Feature Bar Charts', 'Visible', 'off');
    for p = 1:numel(topIdx)
        subplot(1, numel(topIdx), p);
        meanVals = zeros(numClasses, 1);
        for c = 1:numClasses
            mask = Y == classNames{c};
            meanVals(c) = mean(X(mask, topIdx(p)));
        end
        bar(meanVals);
        set(gca, 'XTickLabel', classNames);
        title(featureNames{topIdx(p)});
        ylabel('Mean value');
        grid on;
    end
    saveas(fig3, fullfile(savePath, 'feature_barcharts.png'));
    fprintf('Saved feature_barcharts.png\n');

    close all;
end
