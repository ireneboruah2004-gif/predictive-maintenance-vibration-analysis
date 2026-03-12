function results = compareModels(featureTable)
% COMPAREMODELS  Train and evaluate k-NN (k=3,5,7) and Decision Tree,
% then produce a comparison bar chart. No toolboxes required.
%
%   results = compareModels(featureTable)
%
%   Output
%       results - table with Model, Accuracy, Precision, Recall, F1

    X = table2array(featureTable(:, 1:end-1));
    Y = featureTable.Label;
    classNames = categories(Y);
    numClasses = numel(classNames);
    nSamples   = size(X, 1);
    K = 5;  % CV folds

    models = {'k-NN (k=3)', 'k-NN (k=5)', 'k-NN (k=7)', 'Decision Tree'};
    nModels = numel(models);

    accuracy  = zeros(nModels, 1);
    macroPrec = zeros(nModels, 1);
    macroRec  = zeros(nModels, 1);
    macroF1   = zeros(nModels, 1);

    % Create fold indices once
    indices  = randperm(nSamples);
    foldSize = floor(nSamples / K);

    for m = 1:nModels
        cvPred = Y;  % pre-allocate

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

            switch m
                case {1, 2, 3}
                    kVal = [3, 5, 7];
                    mu_f    = mean(Xtr, 1);
                    sigma_f = std(Xtr, 0, 1);
                    foldModel.X          = (Xtr - mu_f) ./ (sigma_f + eps);
                    foldModel.Y          = Ytr;
                    foldModel.k          = kVal(m);
                    foldModel.mu         = mu_f;
                    foldModel.sigma      = sigma_f;
                    foldModel.classNames = classNames;
                    cvPred(testIdx) = knnPredict(foldModel, Xte);

                case 4
                    treeMdl = buildDecisionTree(Xtr, Ytr, classNames, 12);
                    cvPred(testIdx) = decisionTreePredict(treeMdl, Xte);
            end
        end

        accuracy(m) = sum(cvPred == Y) / nSamples * 100;

        % Per-class metrics
        C = zeros(numClasses);
        for i = 1:nSamples
            trueIdx = find(classNames == string(Y(i)));
            predIdx = find(classNames == string(cvPred(i)));
            C(trueIdx, predIdx) = C(trueIdx, predIdx) + 1;
        end
        prec = zeros(numClasses, 1);
        rec  = zeros(numClasses, 1);
        f1   = zeros(numClasses, 1);
        for c = 1:numClasses
            tp = C(c,c);
            fp = sum(C(:,c)) - tp;
            fn = sum(C(c,:)) - tp;
            prec(c) = tp / (tp + fp + eps);
            rec(c)  = tp / (tp + fn + eps);
            f1(c)   = 2*prec(c)*rec(c) / (prec(c)+rec(c)+eps);
        end
        macroPrec(m) = mean(prec);
        macroRec(m)  = mean(rec);
        macroF1(m)   = mean(f1);

        fprintf('  %-18s | Accuracy: %5.2f%% | F1: %.3f\n', models{m}, accuracy(m), macroF1(m));
    end

    results = table(models', accuracy, macroPrec, macroRec, macroF1, ...
        'VariableNames', {'Model','Accuracy','Precision','Recall','F1'});

    %% Comparison bar chart
    fig = figure('Name', 'Model Comparison', 'Visible', 'off', ...
                 'Position', [100 100 700 400]);
    barData = [accuracy, macroPrec*100, macroRec*100, macroF1*100];
    b = bar(barData);
    set(gca, 'XTickLabel', models);
    ylabel('Score (%)');
    title('Model Comparison — 5-Fold Cross-Validation');
    legend({'Accuracy', 'Precision', 'Recall', 'F1-Score'}, 'Location', 'southoutside', ...
           'Orientation', 'horizontal');
    grid on;
    ylim([0 105]);

    % Add value labels on bars
    for k = 1:numel(b)
        xData = b(k).XEndPoints;
        yData = b(k).YEndPoints;
        for j = 1:numel(xData)
            text(xData(j), yData(j)+1.5, sprintf('%.1f', yData(j)), ...
                'HorizontalAlignment', 'center', 'FontSize', 7);
        end
    end

    saveas(fig, fullfile('results', 'model_comparison.png'));
    writetable(results, fullfile('results', 'model_comparison.csv'));
    fprintf('Saved model_comparison.png & model_comparison.csv\n');
    close(fig);
end
