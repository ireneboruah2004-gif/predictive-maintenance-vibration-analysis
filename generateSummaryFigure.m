function generateSummaryFigure(rawData, featureTable, trainedModel, Fs)
% GENERATESUMMARYFIGURE  Create a single 2x3 summary figure combining
% all key results. Great for README / portfolio display.
%
%   generateSummaryFigure(rawData, featureTable, trainedModel, Fs)

    if nargin < 4, Fs = 12000; end

    X = table2array(featureTable(:, 1:end-1));
    Y = featureTable.Label;
    classNames = categories(Y);
    numClasses = numel(classNames);

    fig = figure('Name', 'Project Summary', 'Visible', 'off', ...
                 'Position', [50 50 1400 800], 'Color', 'w');

    %% Panel 1 — Sample signals (one per class)
    subplot(2,3,1);
    colours = lines(numClasses);
    hold on;
    for c = 1:numClasses
        idx = find(rawData.Label == classNames{c}, 1);
        sig = rawData.Signal{idx};
        t = (0:length(sig)-1) / Fs;
        plot(t(1:min(2000,end)), sig(1:min(2000,end)), 'Color', colours(c,:));
    end
    hold off;
    xlabel('Time (s)'); ylabel('Amplitude');
    title('Sample Vibration Signals');
    legend(classNames, 'Location', 'best', 'FontSize', 7);
    grid on;

    %% Panel 2 — Frequency spectra
    subplot(2,3,2);
    hold on;
    for c = 1:numClasses
        idx = find(rawData.Label == classNames{c}, 1);
        sig = preprocessSignal(rawData.Signal{idx}, Fs);
        N = length(sig);
        Yf = fft(sig);
        P2 = abs(Yf/N);
        P1 = P2(1:floor(N/2)+1);
        P1(2:end-1) = 2*P1(2:end-1);
        f = Fs*(0:floor(N/2))/N;
        plot(f, P1, 'Color', colours(c,:));
    end
    hold off;
    xlabel('Frequency (Hz)'); ylabel('|P(f)|');
    title('Frequency Spectra');
    legend(classNames, 'Location', 'best', 'FontSize', 7);
    grid on;
    xlim([0 6000]);

    %% Panel 3 — PCA scatter
    subplot(2,3,3);
    [~, score, explained] = calcPCA(X);
    hold on;
    for c = 1:numClasses
        mask = Y == classNames{c};
        scatter(score(mask,1), score(mask,2), 15, colours(c,:), 'filled', ...
                'MarkerFaceAlpha', 0.6);
    end
    hold off;
    xlabel(sprintf('PC1 (%.1f%%)', explained(1)));
    ylabel(sprintf('PC2 (%.1f%%)', explained(2)));
    title('PCA — Feature Space');
    legend(classNames, 'Location', 'best', 'FontSize', 7);
    grid on;

    %% Panel 4 — Confusion matrix
    subplot(2,3,4);
    Ypred = knnPredict(trainedModel, X);
    C = zeros(numClasses);
    for i = 1:numel(Y)
        ti = find(classNames == string(Y(i)));
        pi = find(classNames == string(Ypred(i)));
        C(ti, pi) = C(ti, pi) + 1;
    end
    imagesc(C); colorbar; colormap(flipud(hot));
    set(gca, 'XTick', 1:numClasses, 'XTickLabel', classNames, ...
             'YTick', 1:numClasses, 'YTickLabel', classNames);
    xlabel('Predicted'); ylabel('True');
    title('Confusion Matrix');
    for r = 1:numClasses
        for cc = 1:numClasses
            text(cc, r, num2str(C(r,cc)), 'HorizontalAlignment', 'center', ...
                'FontWeight', 'bold', 'Color', 'b');
        end
    end

    %% Panel 5 — Feature importance (top 5 by variance)
    subplot(2,3,5);
    featureNames = featureTable.Properties.VariableNames(1:end-1);
    variances = var(X);
    [sortedVar, sortIdx] = sort(variances, 'descend');
    topN = min(6, numel(sortIdx));
    barh(sortedVar(topN:-1:1));
    set(gca, 'YTickLabel', featureNames(sortIdx(topN:-1:1)));
    xlabel('Variance');
    title('Top Features by Variance');
    grid on;

    %% Panel 6 — Per-class metrics
    subplot(2,3,6);
    prec = zeros(numClasses, 1);
    rec  = zeros(numClasses, 1);
    f1   = zeros(numClasses, 1);
    for c = 1:numClasses
        tp = C(c,c);
        fp = sum(C(:,c)) - tp;
        fn = sum(C(c,:)) - tp;
        prec(c) = tp/(tp+fp+eps);
        rec(c)  = tp/(tp+fn+eps);
        f1(c)   = 2*prec(c)*rec(c)/(prec(c)+rec(c)+eps);
    end
    barData = [prec, rec, f1] * 100;
    b = bar(barData);
    set(gca, 'XTickLabel', classNames);
    ylabel('%');
    title('Classification Metrics');
    legend({'Precision','Recall','F1'}, 'Location', 'southoutside', ...
           'Orientation', 'horizontal', 'FontSize', 7);
    ylim([0 110]);
    grid on;

    %% Save
    sgtitle('Predictive Maintenance Using Vibration Analysis', ...
            'FontSize', 14, 'FontWeight', 'bold');
    saveas(fig, fullfile('results', 'summary_figure.png'));
    % Also save high-res version
    print(fig, fullfile('results', 'summary_figure_hd'), '-dpng', '-r200');
    fprintf('Saved summary_figure.png (and HD version)\n');
    close(fig);
end
